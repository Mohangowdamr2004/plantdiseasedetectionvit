"""
train_v3.py  (Phase 2)
----------------------
Real-world fine-tuning v3. Same recipe, augmentation, optimiser, sampler and selection rule as ml/realworld/train_rw.py (v2) -- imported, not copied -- but the data come from
the leakage-checked partition file ml/realworld/data_v3/partitions_v3.csv:

  train        existing field train images (Stage A corrected) + new-source train families (PlantCity / GVLiD vineyards) + capped validated Mendeley controlled images (domain stays
               'controlled_background') + a PlantVillage replay buffer
  model select val_model (field only, family- / vineyard- / dataset-disjoint from train): best epoch by macro-F1, early stopping
  NEVER READ   val_policy, dev_test, locked_test. A hard assertion at start-up proves that no path or SHA-256 of those roles is in the training list.

Initial weights are READ from an existing checkpoint; outputs go to ml/<arch>/runs/<run-name>/ (never overwritten).

    python -m ml.realworld.train_v3 --arch vit --run-name vit_b16_rw_v3 --init ml/vit/runs/vit_b16_rw_v2/best --epochs 6 --batch-size 4 --grad-accum 8 --lr 2e-5 --patience 2
"""
import argparse
import collections
import csv
import hashlib
import json
import logging
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from ml.common.checkpoint import ARCH_DEFAULTS, build_arch, safe_torch_load, save_checkpoint
from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping, load_split
from ml.realworld.train_rw import (ARCH_DIR, Samples, cosine_with_warmup, evaluate, free_ram_gb, make_transforms, plot_curves, preflight)

logger = logging.getLogger("train_v3")
PARTITIONS = PROJECT_ROOT / "ml" / "realworld" / "data_v3" / "partitions_v3.csv"
FORBIDDEN_ROLES = {"val_policy", "dev_test", "locked_test"}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True, choices=sorted(ARCH_DIR))
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--head-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--lab-per-class", type=int, default=40, help="PlantVillage replay photographs per class")
    ap.add_argument("--mendeley-per-class", type=int, default=30, help="validated Mendeley controlled images per class (one per family), cap")
    ap.add_argument("--lab-val", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--val-workers", type=int, default=1)
    ap.add_argument("--min-free-vram-mib", type=int, default=None)
    ap.add_argument("--min-free-ram-gb", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--max-train-samples", type=int, default=None, help="smoke test only")
    ap.add_argument("--max-val-samples", type=int, default=None, help="smoke test only")
    args = ap.parse_args()

    out = PROJECT_ROOT / "ml" / ARCH_DIR[args.arch] / "runs" / args.run_name
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists: versioned checkpoints are never overwritten -- choose a new --run-name")
    preflight(args)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "train.log")])
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed), torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, c2i = load_class_mapping()
    nc = len(classes)
    logger.info("device=%s args=%s", device, vars(args))

    # ---- model ----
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

    # ---- data from the partition file ----
    rows = list(csv.DictReader(open(PARTITIONS, encoding="utf-8")))
    rng = random.Random(args.seed)
    field_train = [r for r in rows if r["role"] == "train"]
    field_val = [r for r in rows if r["role"] == "val_model"]
    mend_by = collections.defaultdict(dict)
    for r in sorted((r for r in rows if r["role"] == "controlled_train"), key=lambda r: hashlib.sha256((r["path"] + str(args.seed)).encode()).hexdigest()):
        mend_by[r["label"]].setdefault(r["group"], r)      # one image per Mendeley family
    mend = [r for lab in sorted(mend_by) for r in list(mend_by[lab].values())[:args.mendeley_per_class]]
    lab_train, _ = load_split("train")
    by = collections.defaultdict(list)
    for s in lab_train:
        by[s.label].append(s)
    lab = [(s.path, s.label, "plantvillage") for c in range(nc) for s in rng.sample(by[c], min(args.lab_per_class, len(by[c])))]
    lab_val_all, _ = load_split("val")
    lab_val = [(s.path, s.label, "plantvillage") for s in rng.sample(lab_val_all, args.lab_val)]
    A = lambda rs: [(str(PROJECT_ROOT / r["path"]), c2i[r["label"]], r["source"]) for r in rs]  # noqa: E731
    rw_train, rw_val, mend_items = A(field_train), A(field_val), A(mend)
    train = rw_train + mend_items + lab

    # ---- hard leakage guard: nothing from the forbidden roles may be in the training list (by path AND by SHA-256 where known) ----
    forbidden_paths = {str(PROJECT_ROOT / r["path"]) for r in rows if r["role"] in FORBIDDEN_ROLES}
    forbidden_sha = {r["sha256"] for r in rows if r["role"] in FORBIDDEN_ROLES and r["sha256"]}
    assert not ({p for p, _, _ in train} & forbidden_paths), "LEAKAGE: a val_policy / dev_test / locked_test image is in the training list"
    assert not ({r["sha256"] for r in field_train + mend if r["sha256"]} & forbidden_sha), "LEAKAGE: identical bytes in training and a forbidden role"
    assert not ({p for p, _, _ in train} & {p for p, _, _ in rw_val}), "LEAKAGE: training image in val_model"
    assert all(r["domain"] != "controlled_background" for r in field_train + field_val), "controlled-background image in a field role"
    assert all(r["domain"] == "controlled_background" for r in mend), "Mendeley images must stay labelled controlled_background"
    logger.info("leakage guard passed (%d forbidden-role paths checked)", len(forbidden_paths))

    if args.max_train_samples:
        train = rng.sample(train, args.max_train_samples)
    logger.info("train: %d field (%d new-source) + %d controlled Mendeley + %d PlantVillage replay; val_model: %d field + %d PlantVillage",
                len(rw_train), sum(1 for r in field_train if r["source"] in ("plantcity", "gvlid", "portugal")), len(mend_items), len(lab), len(rw_val), len(lab_val))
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
    cw = torch.tensor([(sum(cnt.values()) / (nc * max(cnt[c], 1))) ** 0.5 for c in range(nc)], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=(cw / cw.mean()).to(device), label_smoothing=args.label_smoothing)

    lr = args.lr or {"vit": 2e-5, "mobilenetv2": 2e-4, "cnn": 5e-4}[args.arch]
    head_lr = args.head_lr or lr * 5
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in hid], "lr": lr}, {"params": head, "lr": head_lr}], weight_decay=args.weight_decay)
    spe = len(tl) // args.grad_accum
    sched = cosine_with_warmup(opt, spe * args.epochs, int(0.06 * spe * args.epochs))
    history, best, stale = [], {"val_rw_macro_f1": -1.0, "epoch": 0}, 0
    t_run, stop, status = time.perf_counter(), "all epochs completed", "completed"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    part_sha = file_sha256(PARTITIONS)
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
                if i % 200 == 0 or i == len(tl):
                    logger.info("epoch %d batch %d/%d loss %.4f acc %.4f %.1f img/s | VRAM peak %d MiB | free RAM %.2f GB", epoch, i, len(tl), run_loss / seen, correct / seen,
                                seen / (time.perf_counter() - t0), torch.cuda.max_memory_allocated() // 2**20 if device.type == "cuda" else 0, free_ram_gb())
            model.eval()
            v_rw, v_lab = evaluate(fn, vl_rw, device, nc), evaluate(fn, vl_lab, device, nc)
            rec = {"epoch": epoch, "train_loss": run_loss / seen, "train_acc": correct / seen, "val_rw_acc": v_rw["acc"], "val_rw_macro_f1": v_rw["macro_f1"], "val_rw_loss": v_rw["loss"],
                   "val_lab_acc": v_lab["acc"], "seconds": time.perf_counter() - t0}
            history.append(rec)
            logger.info("EPOCH %d train_loss %.4f acc %.4f | field val acc %.4f macroF1 %.4f | PlantVillage val acc %.4f | %.0fs", epoch, rec["train_loss"], rec["train_acc"],
                        v_rw["acc"], v_rw["macro_f1"], v_lab["acc"], rec["seconds"])
            if v_rw["macro_f1"] > best["val_rw_macro_f1"]:
                best = {"val_rw_macro_f1": v_rw["macro_f1"], "val_rw_acc": v_rw["acc"], "val_lab_acc": v_lab["acc"], "epoch": epoch}
                meta = {"selected_on": "field val_model macro-F1 (partitions_v3)", **best, "init_checkpoint": args.init, "args": vars(args), "torch": torch.__version__,
                        "partition_file": "ml/realworld/data_v3/partitions_v3.csv", "partition_sha256": part_sha, "n_train": len(train), "locked_test_used": False}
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
        status, stop = "interrupted", "interrupted (best checkpoint so far is kept)"
        logger.error(stop)
    except Exception as exc:  # noqa: BLE001
        status, stop = "failed", f"{type(exc).__name__}: {str(exc)[:400]}"
        logger.exception("training failed")
        raise
    finally:
        ck = (out / "best" / "model.safetensors") if args.arch == "vit" else (out / "best.pt")
        json.dump({"run_name": args.run_name, "arch": args.arch, "init": args.init, "status": status, "best": best, "epochs_completed": len(history), "stop_reason": stop,
                   "test_split_used": False, "locked_test_used": False, "wall_clock_seconds": time.perf_counter() - t_run, "partition_sha256": part_sha,
                   "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "best_checkpoint": str(ck.relative_to(PROJECT_ROOT)) if ck.exists() else None,
                   "best_checkpoint_sha256": file_sha256(ck) if ck.exists() else None, "torch": torch.__version__, "args": vars(args)}, open(out / "training_summary.json", "w"), indent=2)
        if history:
            plot_curves(history, out / "training_curves.png")
        del tl, vl_rw, vl_lab
        if device.type == "cuda":
            torch.cuda.empty_cache()
    logger.info("done (%s): %s", status, best)


if __name__ == "__main__":
    main()
