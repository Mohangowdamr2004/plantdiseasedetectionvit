"""
train_rw.py  (Phase 3)
----------------------
Fine-tunes ONE of the three existing classifiers on REAL-WORLD photographs (ml/realworld/data/splits.csv), writing a NEW, separately versioned checkpoint.
The original checkpoints are never opened for writing: initial weights are READ from them (--init), outputs go to ml/<arch>/runs/<run-name>/.

  train data    real-world rows with split == "train"  (+ --lab-per-class PlantVillage TRAIN photographs per class as a replay buffer, so laboratory accuracy and the
                classes that have no real-world photograph are not forgotten)
  model select  val_model rows (real-world, group-disjoint from train) -> best epoch by macro-F1;  the PlantVillage VALIDATION sample is reported alongside
  never used    split == "test" / "val_policy" (those are for the final evaluation / thresholds), the PlantVillage test split.

Real-world augmentation: strong random-resized crops (partial leaves, distance), flips / rotations (orientation), colour jitter (sunlight / shadow), blur and
down-up-sampling (low-quality photographs), random erasing (occlusion). Class imbalance: square-root inverse-frequency sampling + class-weighted loss.

    python -m ml.realworld.train_rw --arch mobilenetv2 --run-name mnv2_rw_v2 --init ml/mobilenet/runs/mnv2_v1/best.pt --epochs 12
"""
import argparse
import collections
import csv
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
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from ml.common.checkpoint import ARCH_DEFAULTS, build_arch, safe_torch_load, save_checkpoint
from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping, load_split

logger = logging.getLogger("train_rw")
DATA = PROJECT_ROOT / "ml" / "realworld" / "data"
ARCH_DIR = {"vit": "vit", "mobilenetv2": "mobilenet", "cnn": "cnn"}


class LowQuality:
    """Down-up-sampling + blur: a cheap model of a small, soft, compressed web / phone photograph."""

    def __init__(self, p=0.25):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        w, h = img.size
        s = random.uniform(0.3, 0.7)
        img = img.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        if random.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 2.0)))
        return img


def make_transforms(size, mean, std):
    inter = T.InterpolationMode.BILINEAR
    train = T.Compose([
        T.RandomResizedCrop(size, scale=(0.25, 1.0), ratio=(0.75, 1.33), interpolation=inter),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(p=0.3), T.RandomRotation(30),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.35, hue=0.04),
        T.RandomGrayscale(0.03), LowQuality(0.25),
        T.ToTensor(), T.Normalize(mean, std), T.RandomErasing(p=0.2, scale=(0.02, 0.12), value=0)])
    evalt = T.Compose([T.Resize((size, size), interpolation=inter), T.ToTensor(), T.Normalize(mean, std)])
    return train, evalt


class Samples(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        with Image.open(p) as im:
            return self.tf(im.convert("RGB")), y


def read_split(split, c2i):
    out = []
    for r in csv.DictReader(open(DATA / "splits.csv", encoding="utf-8")):
        if r["split"] == split:
            out.append((str(PROJECT_ROOT / r["path"]), c2i[r["label"]], r["dataset"]))
    return out


def cosine_with_warmup(opt, total, warm):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))


@torch.no_grad()
def evaluate(fn, loader, device, nc):
    crit = nn.CrossEntropyLoss(reduction="sum")
    loss, preds, labels = 0.0, [], []
    for x, y in loader:
        lg = fn(x.to(device, non_blocking=True)).float()
        loss += crit(lg, y.to(device)).item()
        preds.append(lg.argmax(1).cpu()), labels.append(y)
    p, l = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return {"loss": loss / len(l), "acc": float((p == l).mean()), "macro_f1": float(f1_score(l, p, average="macro", labels=list(range(nc)), zero_division=0))}


MIN_FREE_VRAM_MIB = {"vit": 2900, "mobilenetv2": 1800, "cnn": 1200}      # measured peak + headroom (docs/MODEL_TRAINING.md; GTX 1650, fp32)


def free_ram_gb():
    """Free physical memory in GB (Windows GlobalMemoryStatusEx; no extra dependency)."""
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    ms = MS()
    ms.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return ms.ullAvailPhys / 2**30


def gpu_holders():
    import subprocess
    try:
        return subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"(nvidia-smi unavailable: {e})"


def preflight(args):
    """Refuses to start a run that is known to fail: not enough free VRAM (another process holds the GPU) or not enough free RAM for the DataLoader workers."""
    if torch.cuda.is_available():
        need = args.min_free_vram_mib or MIN_FREE_VRAM_MIB[args.arch]
        free = torch.cuda.mem_get_info()[0] // 2**20
        if free < need:
            raise SystemExit(f"PREFLIGHT FAILED: only {free} MiB of VRAM is free, {need} MiB are needed for {args.arch}. Processes on the GPU:\n{gpu_holders()}\n"
                             "Stop the process that holds the GPU (check its PID and command line first) and start again.")
    if free_ram_gb() < args.min_free_ram_gb:
        raise SystemExit(f"PREFLIGHT FAILED: only {free_ram_gb():.2f} GB of RAM is free (< {args.min_free_ram_gb} GB); each DataLoader worker needs ~0.3 GB. Close other programs or lower --workers.")


def plot_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], marker="o", label="train loss (augmented)")
    ax[0].plot(ep, [h["val_rw_loss"] for h in history], marker="o", label="real-world validation loss")
    ax[0].set_title("Loss"), ax[0].set_xlabel("epoch"), ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], marker="o", label="train accuracy (augmented)")
    ax[1].plot(ep, [h["val_rw_acc"] for h in history], marker="o", label="real-world validation accuracy")
    ax[1].plot(ep, [h["val_lab_acc"] for h in history], marker="o", label="PlantVillage validation accuracy")
    ax[1].set_title("Accuracy"), ax[1].set_xlabel("epoch"), ax[1].legend()
    fig.tight_layout(), fig.savefig(path, dpi=130), plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True, choices=sorted(ARCH_DIR))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--init", required=True, help="existing checkpoint to START from (read only): ViT directory or .pt file")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--head-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--lab-per-class", type=int, default=40)
    ap.add_argument("--lab-val", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=3, help="training DataLoader workers (each re-imports torch: ~0.3 GB RAM each on Windows)")
    ap.add_argument("--val-workers", type=int, default=1, help="validation workers; NOT persistent, so they exist only while a validation pass runs")
    ap.add_argument("--min-free-vram-mib", type=int, default=None, help="refuse to start when less VRAM than this is free (default by architecture)")
    ap.add_argument("--min-free-ram-gb", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--max-train-samples", type=int, default=None, help="smoke test only")
    ap.add_argument("--max-val-samples", type=int, default=None, help="smoke test only")
    args = ap.parse_args()

    out = PROJECT_ROOT / "ml" / ARCH_DIR[args.arch] / "runs" / args.run_name
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists: versioned checkpoints are never overwritten -- choose a new --run-name")
    preflight(args)                      # before anything is written: a refused start leaves no run directory behind
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "train.log")])
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed), torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, c2i = load_class_mapping()
    nc = len(classes)
    logger.info("device=%s args=%s", device, vars(args))

    # ---- model (initial weights are READ from the existing checkpoint) ----
    init = PROJECT_ROOT / args.init
    if args.arch == "vit":
        from ml.vit.vit_model import load_vit, save_vit
        model, processor, ck_classes = load_vit(init, device="cpu", eager_attention=False)
        size, mean, std = processor.size["height"], list(processor.image_mean), list(processor.image_std)
        fn = lambda x: model(pixel_values=x).logits  # noqa: E731
        head = list(model.classifier.parameters())
    else:
        ck = safe_torch_load(init)
        ck_classes = ck["classes"]
        model, _ = build_arch(args.arch, nc, pretrained=False)
        model.load_state_dict(ck["state_dict"])
        d = ARCH_DEFAULTS[args.arch]
        size, mean, std = d["image_size"], d["mean"], d["std"]
        fn = model
        head = list(model.classifier.parameters())
    assert list(ck_classes) == list(classes), "class order of the initial checkpoint differs from the canonical mapping"
    model.to(device)
    train_tf, eval_tf = make_transforms(size, mean, std)

    # ---- data ----
    rw_train, rw_val = read_split("train", c2i), read_split("val_model", c2i)
    lab_train, _ = load_split("train")
    by = collections.defaultdict(list)
    for s in lab_train:
        by[s.label].append(s)
    rng = random.Random(args.seed)
    lab = [(s.path, s.label, "plantvillage") for c in range(nc) for s in rng.sample(by[c], min(args.lab_per_class, len(by[c])))]
    lab_val_all, _ = load_split("val")
    lab_val = [(s.path, s.label, "plantvillage") for s in rng.sample(lab_val_all, args.lab_val)]
    train = rw_train + lab
    if args.max_train_samples:
        train = rng.sample(train, args.max_train_samples)
    cnt_rw = collections.Counter(y for _, y, _ in rw_train)
    logger.info("train: %d real-world + %d laboratory replay; val_model: %d real-world + %d laboratory", len(rw_train), len(lab), len(rw_val), len(lab_val))
    # square-root inverse-frequency sampling over ALL training samples (class frequency counted on the combined set)
    cnt = collections.Counter(y for _, y, _ in train)
    sw = np.array([cnt[y] ** -0.5 for _, y, _ in train])
    sampler = WeightedRandomSampler(sw, num_samples=len(train), replacement=True, generator=torch.Generator().manual_seed(args.seed))
    if args.max_val_samples:
        rw_val, lab_val = rw_val[:args.max_val_samples], lab_val[:args.max_val_samples]
    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0, prefetch_factor=2 if args.workers else None)
    kwv = dict(num_workers=args.val_workers, pin_memory=device.type == "cuda", persistent_workers=False, prefetch_factor=2 if args.val_workers else None)
    tl = DataLoader(Samples([(p, y) for p, y, _ in train], train_tf), batch_size=args.batch_size, sampler=sampler, drop_last=True, **kw)
    vl_rw = DataLoader(Samples([(p, y) for p, y, _ in rw_val], eval_tf), batch_size=args.batch_size, **kwv)
    vl_lab = DataLoader(Samples([(p, y) for p, y, _ in lab_val], eval_tf), batch_size=args.batch_size, **kwv)
    logger.info("preflight passed; after the model was loaded: free VRAM %d MiB, free RAM %.2f GB; workers: train %d (persistent), validation %d (not persistent)",
                torch.cuda.mem_get_info()[0] // 2**20 if device.type == "cuda" else -1, free_ram_gb(), args.workers, args.val_workers)
    cw = torch.tensor([(sum(cnt.values()) / (nc * max(cnt[c], 1))) ** 0.5 for c in range(nc)], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=(cw / cw.mean()).to(device), label_smoothing=args.label_smoothing)

    lr = args.lr or {"vit": 2e-5, "mobilenetv2": 2e-4, "cnn": 5e-4}[args.arch]
    head_lr = args.head_lr or lr * 5
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in hid], "lr": lr}, {"params": head, "lr": head_lr}], weight_decay=args.weight_decay)
    spe = len(tl) // args.grad_accum
    sched = cosine_with_warmup(opt, spe * args.epochs, int(0.06 * spe * args.epochs))
    history, best, stale = [], {"val_rw_macro_f1": -1.0, "epoch": 0}, 0
    t_run = time.perf_counter()
    stop = "all epochs completed"
    status = "completed"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            t0, run_loss, correct, seen = time.perf_counter(), 0.0, 0, 0
            opt.zero_grad(set_to_none=True)
            for i, (x, y) in enumerate(tl, 1):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                lg = fn(x).float()
                loss = crit(lg, y)
                (loss / args.grad_accum).backward()
                if i % args.grad_accum == 0:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(), sched.step()
                    opt.zero_grad(set_to_none=True)
                run_loss += loss.item() * y.numel()
                correct += (lg.argmax(1) == y).sum().item()
                seen += y.numel()
                if i % 100 == 0 or i == len(tl):
                    logger.info("epoch %d batch %d/%d loss %.4f acc %.4f %.1f img/s | VRAM peak %d MiB | free RAM %.2f GB", epoch, i, len(tl), run_loss / seen, correct / seen,
                            seen / (time.perf_counter() - t0), torch.cuda.max_memory_allocated() // 2**20 if device.type == "cuda" else 0, free_ram_gb())
            model.eval()
            v_rw, v_lab = evaluate(fn, vl_rw, device, nc), evaluate(fn, vl_lab, device, nc)
            rec = {"epoch": epoch, "train_loss": run_loss / seen, "train_acc": correct / seen, "val_rw_acc": v_rw["acc"], "val_rw_macro_f1": v_rw["macro_f1"], "val_rw_loss": v_rw["loss"],
                   "val_lab_acc": v_lab["acc"], "seconds": time.perf_counter() - t0, "vram_peak_mib": torch.cuda.max_memory_allocated() // 2**20 if device.type == "cuda" else 0}
            history.append(rec)
            logger.info("EPOCH %d train_loss %.4f acc %.4f | real-world val acc %.4f macroF1 %.4f | PlantVillage val acc %.4f | %.0fs", epoch, rec["train_loss"], rec["train_acc"],
                        v_rw["acc"], v_rw["macro_f1"], v_lab["acc"], rec["seconds"])
            if v_rw["macro_f1"] > best["val_rw_macro_f1"]:
                best = {"val_rw_macro_f1": v_rw["macro_f1"], "val_rw_acc": v_rw["acc"], "val_lab_acc": v_lab["acc"], "epoch": epoch}
                meta = {"selected_on": "real-world val_model macro-F1", **best, "init_checkpoint": args.init, "args": vars(args), "torch": torch.__version__,
                        "train_images_real_world": len(rw_train), "train_images_lab_replay": len(lab), "data": "ml/realworld/data/splits.csv"}
                if args.arch == "vit":
                    save_vit(model, processor, out / "best", classes, meta=meta)
                else:
                    save_checkpoint(out / "best.pt", model, args.arch, classes, meta=meta)
                stale = 0
                logger.info("new best (epoch %d)", epoch)
            else:
                stale += 1
            json.dump(history, open(out / "history.json", "w"), indent=2)
            if args.patience and stale >= args.patience:
                stop = f"early stopping: no improvement for {stale} epochs"
                break
            if args.max_minutes and (time.perf_counter() - t_run) / 60 > args.max_minutes and epoch < args.epochs:
                stop = f"time budget {args.max_minutes} min reached after epoch {epoch}"
                break
    except KeyboardInterrupt:
        status, stop = "interrupted", "interrupted by the user (best checkpoint so far is kept)"
        logger.error(stop)
    except Exception as exc:  # noqa: BLE001 - recorded, then re-raised: a failure is never silent
        status, stop = "failed", f"{type(exc).__name__}: {str(exc)[:400]}"
        logger.exception("training failed")
        raise
    finally:
        sha = None
        ck = (out / "best" / "model.safetensors") if args.arch == "vit" else (out / "best.pt")
        if ck.exists():
            import hashlib
            h = hashlib.sha256()
            with open(ck, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
            sha = h.hexdigest()
        json.dump({"run_name": args.run_name, "arch": args.arch, "init": args.init, "status": status, "best": best, "epochs_completed": len(history), "stop_reason": stop,
                   "test_split_used": False, "wall_clock_seconds": time.perf_counter() - t_run, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                   "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20 if device.type == "cuda" else None, "best_checkpoint": str(ck.relative_to(PROJECT_ROOT)) if ck.exists() else None,
                   "best_checkpoint_sha256": sha, "torch": torch.__version__, "args": vars(args)}, open(out / "training_summary.json", "w"), indent=2)
        if history:
            plot_curves(history, out / "training_curves.png")
        del tl, vl_rw, vl_lab                       # stops the DataLoader worker processes
        if device.type == "cuda":
            torch.cuda.empty_cache()
    logger.info("done (%s): %s", status, best)

if __name__ == "__main__":
    main()
