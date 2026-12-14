"""
train_vit.py
------------
Fine-tunes a pretrained Vision Transformer on the PlantVillage train split.

  * Uses ONLY the train and validation splits (the test split is never loaded here).
  * Checkpoint selection uses VALIDATION accuracy (ties broken by lower val loss).
  * Saves: best/ (selected model), last.pt (resumable state), history.json,
    training_summary.json (real wall-clock time, peak GPU memory, model size).

Run from the project root:
    .venv-plantify\\Scripts\\python.exe -m ml.vit.train_vit --run-name vit_b16_v1
Smoke test (a few steps, to measure speed / memory before a real run):
    ... -m ml.vit.train_vit --run-name smoke --max-train-samples 640 --max-val-samples 320 --epochs 1
Resume an interrupted run:
    ... -m ml.vit.train_vit --run-name vit_b16_v1 --resume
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

from ml.common.plantvillage_data import class_counts, load_rgb, load_split
from ml.vit.vit_model import (DEFAULT_BASE, build_vit, count_parameters, dir_size_mb, pick_device, save_vit)

logger = logging.getLogger("train_vit")
RUNS_DIR = Path(__file__).resolve().parent / "runs"


class ImageDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        return self.transform(load_rgb(s.path)), s.label


def make_transforms(processor):
    mean, std = processor.image_mean, processor.image_std
    size = processor.size["height"]
    # Eval transform mirrors the HF ViTImageProcessor: bilinear resize to size x size, rescale, normalise.
    eval_tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR),
                         T.ToTensor(), T.Normalize(mean, std)])
    train_tf = T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.9, 1.1),
                            interpolation=T.InterpolationMode.BILINEAR),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(p=0.2), T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        T.ToTensor(), T.Normalize(mean, std)])
    return train_tf, eval_tf


def set_seed(seed):
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed), torch.cuda.manual_seed_all(seed)


def worker_init(worker_id):
    torch.set_num_threads(1)  # avoid CPU oversubscription across DataLoader workers
    seed = torch.initial_seed() % 2**32
    random.seed(seed), np.random.seed(seed)


def subsample(samples, n, seed):
    if n is None or n >= len(samples):
        return samples
    return random.Random(seed).sample(samples, n)


def build_optimizer(model, lr, head_lr, weight_decay):
    groups = {"decay_body": [], "nodecay_body": [], "decay_head": [], "nodecay_head": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        head = name.startswith("classifier")
        no_decay = p.ndim == 1 or name.endswith(".bias")
        groups[("nodecay_" if no_decay else "decay_") + ("head" if head else "body")].append(p)
    return torch.optim.AdamW([
        {"params": groups["decay_body"], "lr": lr, "weight_decay": weight_decay},
        {"params": groups["nodecay_body"], "lr": lr, "weight_decay": 0.0},
        {"params": groups["decay_head"], "lr": head_lr, "weight_decay": weight_decay},
        {"params": groups["nodecay_head"], "lr": head_lr, "weight_decay": 0.0},
    ])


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
            logits = model(pixel_values=x).logits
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
    ax[0].plot(ep, [h["train_loss"] for h in history], marker="o", label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], marker="o", label="validation")
    ax[0].set_title("Loss"), ax[0].set_xlabel("epoch"), ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], marker="o", label="train")
    ax[1].plot(ep, [h["val_acc"] for h in history], marker="o", label="validation")
    ax[1].set_title("Accuracy"), ax[1].set_xlabel("epoch"), ax[1].legend()
    fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--base-checkpoint", default=DEFAULT_BASE)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2, help="effective batch = batch-size * grad-accum")
    ap.add_argument("--lr", type=float, default=5e-5, help="backbone learning rate")
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=0, help="stop after N epochs without val improvement (0 = off)")
    ap.add_argument("--grad-checkpointing", action="store_true", help="trade speed for memory if OOM")
    ap.add_argument("--no-amp", action="store_true", help="(kept for compatibility; AMP is now off unless --amp)")
    ap.add_argument("--amp", action="store_true",
                    help="fp16 autocast. OFF by default: measured on this GTX 1650 ViT-B/16 trains 14.2 img/s in "
                         "fp32 but only 2.8 img/s with fp16 autocast (no tensor cores)")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop after the epoch that exceeds this wall-clock budget (0 = off)")
    ap.add_argument("--max-train-samples", type=int, default=None, help="smoke tests only")
    ap.add_argument("--max-val-samples", type=int, default=None, help="smoke tests only")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out = RUNS_DIR / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "train.log")])
    set_seed(args.seed)
    device = pick_device()
    use_amp = device.type == "cuda" and args.amp and not args.no_amp
    logger.info("device=%s amp=%s args=%s", device, use_amp, vars(args))

    # ---- data: train + val only ------------------------------------------------
    train_samples, classes = load_split("train")
    val_samples, _ = load_split("val")
    train_samples = subsample(train_samples, args.max_train_samples, args.seed)
    val_samples = subsample(val_samples, args.max_val_samples, args.seed)
    num_classes = len(classes)
    logger.info("train=%d val=%d classes=%d", len(train_samples), len(val_samples), num_classes)

    model, processor = build_vit(classes, args.base_checkpoint, attn_implementation="sdpa")
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)
    train_tf, eval_tf = make_transforms(processor)

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(ImageDataset(train_samples, train_tf), batch_size=args.batch_size, shuffle=True,
                              drop_last=True, num_workers=args.workers, pin_memory=device.type == "cuda",
                              persistent_workers=args.workers > 0, worker_init_fn=worker_init, generator=g,
                              prefetch_factor=4 if args.workers > 0 else None)
    val_loader = DataLoader(ImageDataset(val_samples, eval_tf), batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == "cuda",
                            persistent_workers=args.workers > 0, worker_init_fn=worker_init,
                            prefetch_factor=4 if args.workers > 0 else None)

    # class-imbalance: sqrt-inverse-frequency weights (mean-normalised), computed on TRAIN only
    counts = np.asarray(class_counts(train_samples, num_classes), dtype=np.float64)
    w = np.sqrt(counts.sum() / (num_classes * np.maximum(counts, 1)))
    w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=args.label_smoothing)

    optimizer = build_optimizer(model, args.lr, args.head_lr, args.weight_decay)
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
    params = count_parameters(model)
    logger.info("parameters: %s | steps/epoch=%d total_steps=%d", params, steps_per_epoch, total_steps)

    stale = 0
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_epoch = time.perf_counter()
        run_loss, run_correct, seen = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(pixel_values=x).logits
            loss = criterion(logits.float(), y)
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
            if i % 100 == 0 or i == len(train_loader):
                logger.info("epoch %d  batch %d/%d  loss %.4f  acc %.4f  %.1f img/s", epoch, i, len(train_loader),
                            run_loss / seen, run_correct / seen, seen / (time.perf_counter() - t_epoch))
        train_time = time.perf_counter() - t_epoch

        val = evaluate(model, val_loader, device, use_amp, num_classes)
        epoch_time = time.perf_counter() - t_epoch
        elapsed_train_s += epoch_time
        rec = {"epoch": epoch, "train_loss": run_loss / seen, "train_acc": run_correct / seen,
               "val_loss": val["loss"], "val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
               "lr_body": optimizer.param_groups[0]["lr"], "train_seconds": train_time, "epoch_seconds": epoch_time,
               "train_images_per_second": seen / train_time,
               "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
               "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if device.type == "cuda" else None}
        history.append(rec)
        logger.info("EPOCH %d  train_loss %.4f acc %.4f | val_loss %.4f acc %.4f macroF1 %.4f | %.0fs",
                    epoch, rec["train_loss"], rec["train_acc"], rec["val_loss"], rec["val_acc"],
                    rec["val_macro_f1"], epoch_time)

        # ---- checkpoint selection on VALIDATION metrics only ----
        improved = val["acc"] > best["val_acc"] + 1e-12 or (
            abs(val["acc"] - best["val_acc"]) <= 1e-12 and val["loss"] < best["val_loss"])
        if improved:
            best = {"val_acc": val["acc"], "val_loss": val["loss"], "epoch": epoch}
            save_vit(model, processor, out / "best", classes,
                     meta={"selected_on": "validation accuracy (tie: lower val loss)", **best,
                           "base_checkpoint": args.base_checkpoint, "args": vars(args)})
            logger.info("new best checkpoint (epoch %d, val_acc %.4f) saved to %s", epoch, val["acc"], out / "best")
            stale = 0
        else:
            stale += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "history": history, "best": best, "elapsed_train_s": elapsed_train_s}, last_pt)
        json.dump(history, open(out / "history.json", "w"), indent=2)
        plot_curves(history, out / "training_curves.png")
        if args.patience and stale >= args.patience:
            logger.info("early stopping: no val improvement for %d epochs", stale)
            break
        if args.max_minutes and elapsed_train_s / 60 > args.max_minutes and epoch < args.epochs:
            logger.info("time budget %.0f min reached after epoch %d (LR schedule NOT completed)", args.max_minutes, epoch)
            break

    summary = {
        "run_name": args.run_name, "base_checkpoint": args.base_checkpoint,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__, "mixed_precision_fp16": use_amp,
        "epochs_completed": len(history), "best_epoch": best["epoch"],
        "best_val_acc": best["val_acc"], "best_val_loss": best["val_loss"],
        "total_training_wall_clock_seconds": elapsed_train_s,
        "gpu_peak_allocated_mib": history[-1]["gpu_peak_allocated_mib"] if history else None,
        "gpu_peak_reserved_mib": history[-1]["gpu_peak_reserved_mib"] if history else None,
        "parameters": params,
        "best_checkpoint_size_mb": dir_size_mb(out / "best") if (out / "best").exists() else None,
        "train_images": len(train_samples), "val_images": len(val_samples),
        "effective_batch_size": args.batch_size * args.grad_accum,
        "test_split_used": False,
    }
    json.dump(summary, open(out / "training_summary.json", "w"), indent=2)
    logger.info("TRAINING SUMMARY %s", json.dumps(summary))


if __name__ == "__main__":
    main()
