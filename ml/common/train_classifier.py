"""
train_classifier.py
-------------------
Generic trainer for the two plain-PyTorch image classifiers (MobileNetV2 and the
custom CNN). The ViT has its own script (ml/vit/train_vit.py).

Rules (same as the ViT pipeline):
  * only the TRAIN and VALIDATION splits are loaded; the test split is never touched here
  * best checkpoint = highest validation accuracy (ties: lower validation loss)
  * everything reported is measured: wall-clock time, peak GPU memory, epochs completed

Run from the project root:
    .venv-plantify\\Scripts\\python.exe -m ml.common.train_classifier --arch mobilenetv2 --run-name mnv2_v1
    .venv-plantify\\Scripts\\python.exe -m ml.common.train_classifier --arch cnn --run-name cnn_v1 --epochs 25
Smoke test:
    ... --arch cnn --run-name smoke_cnn --epochs 1 --max-train-samples 640 --max-val-samples 320
"""

import argparse
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from ml.common.checkpoint import ARCH_DEFAULTS, build_arch, save_checkpoint
from ml.common.plantvillage_data import class_counts, load_rgb, load_split

logger = logging.getLogger("train_classifier")
ML_DIR = Path(__file__).resolve().parents[1]


class ImageDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        return self.transform(load_rgb(s.path)), s.label


def make_transforms(size, mean, std):
    eval_tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR),
                         T.ToTensor(), T.Normalize(mean, std)])
    train_tf = T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.9, 1.1), interpolation=T.InterpolationMode.BILINEAR),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(p=0.2), T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        T.ToTensor(), T.Normalize(mean, std)])
    return train_tf, eval_tf


def set_seed(seed):
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed), torch.cuda.manual_seed_all(seed)


def worker_init(_):
    torch.set_num_threads(1)  # avoid CPU oversubscription across DataLoader workers
    seed = torch.initial_seed() % 2**32
    random.seed(seed), np.random.seed(seed)


def subsample(samples, n, seed):
    if n is None or n >= len(samples):
        return samples
    return random.Random(seed).sample(samples, n)


def cosine_with_warmup(optimizer, total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


@torch.no_grad()
def evaluate(model, loader, device, use_amp, num_classes):
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, n = 0.0, 0, 0
    preds, labels = [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        logits = logits.float()
        total_loss += crit(logits, y).item()
        p = logits.argmax(1)
        correct += (p == y).sum().item()
        n += y.numel()
        preds.append(p.cpu()), labels.append(y.cpu())
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return {"loss": total_loss / n, "acc": correct / n,
            "macro_f1": float(f1_score(labels, preds, average="macro", labels=list(range(num_classes)),
                                       zero_division=0))}


def plot_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, key, title in ((ax[0], "loss", "Loss"), (ax[1], "acc", "Accuracy")):
        a.plot(ep, [h["train_" + key] for h in history], marker="o", label="train")
        a.plot(ep, [h["val_" + key] for h in history], marker="o", label="validation")
        a.set_title(title), a.set_xlabel("epoch"), a.legend()
    fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True, choices=sorted(ARCH_DEFAULTS))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 (mobilenetv2 body 3e-4) / 2e-3 (cnn)")
    ap.add_argument("--head-lr", type=float, default=None, help="MobileNetV2 only (default 2e-3)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=0, help="stop after N epochs without val improvement (0 = off)")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after the epoch that exceeds this wall-clock budget (0 = off)")
    ap.add_argument("--amp", action="store_true",
                    help="fp16 autocast. OFF by default: measured on this GTX 1650 it is 4-5x SLOWER than fp32 "
                         "(no tensor cores), see docs/MODEL_TRAINING.md")
    ap.add_argument("--no-pretrained", action="store_true", help="MobileNetV2 from random init (default: ImageNet weights)")
    ap.add_argument("--max-train-samples", type=int, default=None, help="smoke tests / time-limited runs")
    ap.add_argument("--max-val-samples", type=int, default=None, help="smoke tests only")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out = ML_DIR / {"mobilenetv2": "mobilenet", "cnn": "cnn"}[args.arch] / "runs" / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "train.log")])
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and args.amp
    logger.info("device=%s amp=%s args=%s", device, use_amp, vars(args))

    train_samples, classes = load_split("train")
    val_samples, _ = load_split("val")
    train_samples = subsample(train_samples, args.max_train_samples, args.seed)
    val_samples = subsample(val_samples, args.max_val_samples, args.seed)
    num_classes = len(classes)
    logger.info("train=%d val=%d classes=%d", len(train_samples), len(val_samples), num_classes)

    model, weights_source = build_arch(args.arch, num_classes, pretrained=not args.no_pretrained)
    model.to(device)
    d = ARCH_DEFAULTS[args.arch]
    train_tf, eval_tf = make_transforms(d["image_size"], d["mean"], d["std"])

    g = torch.Generator().manual_seed(args.seed)
    pin = device.type == "cuda"
    kw = dict(num_workers=args.workers, pin_memory=pin, persistent_workers=args.workers > 0,
              worker_init_fn=worker_init, prefetch_factor=4 if args.workers > 0 else None)
    train_loader = DataLoader(ImageDataset(train_samples, train_tf), batch_size=args.batch_size, shuffle=True,
                              drop_last=True, generator=g, **kw)
    val_loader = DataLoader(ImageDataset(val_samples, eval_tf), batch_size=args.batch_size * 2, shuffle=False, **kw)

    counts = np.asarray(class_counts(train_samples, num_classes), dtype=np.float64)
    w = np.sqrt(counts.sum() / (num_classes * np.maximum(counts, 1)))
    w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=args.label_smoothing)

    if args.arch == "mobilenetv2":
        lr = args.lr or 3e-4
        head_lr = args.head_lr or 2e-3
        head_params = list(model.classifier.parameters())
        head_ids = {id(p) for p in head_params}
        body_params = [p for p in model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW([{"params": body_params, "lr": lr}, {"params": head_params, "lr": head_lr}],
                                      weight_decay=args.weight_decay)
    else:
        lr = args.lr or 2e-3
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader) // args.grad_accum
    total_steps = steps_per_epoch * args.epochs
    scheduler = cosine_with_warmup(optimizer, total_steps, int(args.warmup_ratio * total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best = [], {"val_acc": -1.0, "val_loss": float("inf"), "epoch": 0}
    start_epoch, elapsed_train_s = 1, 0.0
    last_pt = out / "last.pt"
    if args.resume and last_pt.exists():
        ck = torch.load(last_pt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]), optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"]), scaler.load_state_dict(ck["scaler"])
        history, best = ck["history"], ck["best"]
        start_epoch, elapsed_train_s = ck["epoch"] + 1, ck["elapsed_train_s"]
        logger.info("resumed from epoch %d (best val_acc so far %.4f)", ck["epoch"], best["val_acc"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("arch=%s weights=%s parameters=%d steps/epoch=%d", args.arch, weights_source, n_params, steps_per_epoch)

    stale, stop_reason = 0, "all epochs completed"
    t_run = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_epoch = time.perf_counter()
        run_loss, run_correct, seen, bad_steps = 0.0, 0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            if not torch.isfinite(loss):
                bad_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if bad_steps > 20:
                    raise RuntimeError("loss is not finite for >20 steps; try a lower --lr (and no --amp)")
                continue
            scaler.scale(loss / args.grad_accum).backward()
            if i % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer), scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            run_loss += loss.item() * y.numel()
            run_correct += (logits.argmax(1) == y).sum().item()
            seen += y.numel()
            if i % 200 == 0 or i == len(train_loader):
                logger.info("epoch %d  batch %d/%d  loss %.4f  acc %.4f  %.1f img/s", epoch, i, len(train_loader),
                            run_loss / max(seen, 1), run_correct / max(seen, 1), seen / (time.perf_counter() - t_epoch))
        train_time = time.perf_counter() - t_epoch

        val = evaluate(model, val_loader, device, use_amp, num_classes)
        epoch_time = time.perf_counter() - t_epoch
        elapsed_train_s += epoch_time
        rec = {"epoch": epoch, "train_loss": run_loss / max(seen, 1), "train_acc": run_correct / max(seen, 1),
               "val_loss": val["loss"], "val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
               "lr_body": optimizer.param_groups[0]["lr"], "train_seconds": train_time, "epoch_seconds": epoch_time,
               "train_images_per_second": seen / train_time, "skipped_nonfinite_steps": bad_steps,
               "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None}
        history.append(rec)
        logger.info("EPOCH %d  train_loss %.4f acc %.4f | val_loss %.4f acc %.4f macroF1 %.4f | %.0fs",
                    epoch, rec["train_loss"], rec["train_acc"], rec["val_loss"], rec["val_acc"],
                    rec["val_macro_f1"], epoch_time)

        improved = val["acc"] > best["val_acc"] + 1e-12 or (
            abs(val["acc"] - best["val_acc"]) <= 1e-12 and val["loss"] < best["val_loss"])
        if improved:
            best = {"val_acc": val["acc"], "val_loss": val["loss"], "epoch": epoch}
            save_checkpoint(out / "best.pt", model, args.arch, classes,
                            meta={"selected_on": "validation accuracy (tie: lower val loss)", **best,
                                  "weights_source": weights_source, "args": vars(args),
                                  "torch": torch.__version__})
            logger.info("new best checkpoint (epoch %d, val_acc %.4f) -> %s", epoch, val["acc"], out / "best.pt")
            stale = 0
        else:
            stale += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "history": history, "best": best, "elapsed_train_s": elapsed_train_s}, last_pt)
        json.dump(history, open(out / "history.json", "w"), indent=2)
        plot_curves(history, out / "training_curves.png")
        if args.patience and stale >= args.patience:
            stop_reason = f"early stopping: no val improvement for {stale} epochs"
            break
        if args.max_minutes and (time.perf_counter() - t_run) / 60 > args.max_minutes and epoch < args.epochs:
            stop_reason = f"time budget {args.max_minutes} min reached after epoch {epoch} (LR schedule was not completed)"
            break

    summary = {
        "run_name": args.run_name, "arch": args.arch, "weights_source": weights_source,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__, "mixed_precision_fp16": use_amp,
        "epochs_planned": args.epochs, "epochs_completed": len(history), "stop_reason": stop_reason,
        "best_epoch": best["epoch"], "best_val_acc": best["val_acc"], "best_val_loss": best["val_loss"],
        "total_training_wall_clock_seconds": elapsed_train_s,
        "gpu_peak_allocated_mib": history[-1]["gpu_peak_allocated_mib"] if history else None,
        "parameters": n_params,
        "best_checkpoint_size_mb": (out / "best.pt").stat().st_size / 2**20 if (out / "best.pt").exists() else None,
        "train_images": len(train_samples), "val_images": len(val_samples),
        "effective_batch_size": args.batch_size * args.grad_accum, "seed": args.seed,
        "test_split_used": False,
    }
    json.dump(summary, open(out / "training_summary.json", "w"), indent=2)
    logger.info("TRAINING SUMMARY %s", json.dumps(summary))


if __name__ == "__main__":
    main()
