"""
evaluate_model.py
-----------------
One evaluation path for all three image classifiers, on the SAME held-out test split
(ml/data/manifest.csv, split == "test"). This is the only place the test split is loaded.

    python -m ml.evaluation.evaluate_model --model vit --checkpoint ml/vit/runs/vit_b16_v1/best --name vit_b16_v1
    python -m ml.evaluation.evaluate_model --model mobilenetv2 --checkpoint ml/mobilenet/runs/mnv2_v1/best.pt --name mnv2_v1
    python -m ml.evaluation.evaluate_model --model cnn --checkpoint ml/cnn/runs/cnn_v1/best.pt --name cnn_v1

Writes ml/reports/eval/<name>/{metrics.json, confusion_matrix.png}. Every number comes from running the
checkpoint over the test images; nothing is copied from training logs. Use --limit only for smoke tests
(the output is then marked "partial": true and must not be reported as a result).
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from ml.common.evaluation import compute_metrics, plot_confusion_matrix, time_callable
from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping, load_rgb, load_split

REPORT_DIR = PROJECT_ROOT / "ml" / "reports" / "eval"


class _Ds(torch.utils.data.Dataset):
    def __init__(self, samples, tf):
        self.samples, self.tf = samples, tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        return self.tf(load_rgb(s.path)), s.label


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _dir_or_file_size_mb(p):
    p = Path(p)
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    return sum(f.stat().st_size for f in files) / 2**20


def load_for_eval(model_kind, checkpoint, device):
    """Returns (callable logits_fn(x), info dict with classes/image_size/mean/std/params/artifact_hash/meta)."""
    checkpoint = Path(checkpoint)
    if model_kind == "vit":
        from ml.vit.vit_model import load_vit
        model, processor, classes = load_vit(checkpoint, device=device, eager_attention=False)
        info = {"classes": classes, "image_size": processor.size["height"], "mean": list(processor.image_mean),
                "std": list(processor.image_std), "meta": _read_json(checkpoint / "vit_meta.json"),
                "artifact_hash": _sha256(checkpoint / "model.safetensors")}
        fn = lambda x: model(pixel_values=x).logits  # noqa: E731
    else:
        from ml.common.checkpoint import load_checkpoint
        model, info = load_checkpoint(checkpoint, device=device)
        info["artifact_hash"] = _sha256(checkpoint)
        fn = model
        if info["arch"] != model_kind:
            raise ValueError(f"checkpoint arch {info['arch']} != --model {model_kind}")
    info["params"] = int(sum(p.numel() for p in model.parameters()))
    return fn, model, info


def _read_json(p):
    p = Path(p)
    return json.load(open(p, encoding="utf-8")) if p.is_file() else {}


@torch.no_grad()
def predict_all(fn, loader, device):
    preds, labels, confs = [], [], []
    for x, y in loader:
        logits = fn(x.to(device, non_blocking=True)).float()
        prob = torch.softmax(logits, 1)
        c, p = prob.max(1)
        preds.append(p.cpu()), labels.append(y), confs.append(c.cpu())
    return torch.cat(preds).numpy(), torch.cat(labels).numpy(), torch.cat(confs).numpy()


@torch.no_grad()
def measure_latency(fn, model, size, device_name):
    dev = torch.device(device_name)
    model.to(dev).eval()
    x = torch.randn(1, 3, size, size, device=dev)
    sync = torch.cuda.synchronize if dev.type == "cuda" else None
    return time_callable(lambda: fn(x), n_warmup=5, n_runs=30, sync=sync)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["vit", "mobilenetv2", "cnn"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--limit", type=int, default=None, help="smoke test only: evaluate the first N test images")
    ap.add_argument("--provenance", default="", help="free text recorded in the report, e.g. 'third-party checkpoint'")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    ref_classes, _ = load_class_mapping()
    fn, model, info = load_for_eval(args.model, args.checkpoint, device)
    if list(info["classes"]) != list(ref_classes):
        sys.exit(f"ABORT: checkpoint class order differs from ml/data/class_mapping.json "
                 f"(first mismatch: {[(a, b) for a, b in zip(info['classes'], ref_classes) if a != b][:3]})")

    samples, classes = load_split("test", allow_test=True)
    if args.limit:
        samples = samples[:args.limit]
    tf = T.Compose([T.Resize((info["image_size"], info["image_size"]), interpolation=T.InterpolationMode.BILINEAR),
                    T.ToTensor(), T.Normalize(info["mean"], info["std"])])
    loader = DataLoader(_Ds(samples, tf), batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == "cuda", persistent_workers=False)
    print(f"evaluating {args.name} ({args.model}) on {len(samples)} test images, device={device}", flush=True)
    t0 = time.perf_counter()
    preds, labels, confs = predict_all(fn, loader, device)
    eval_seconds = time.perf_counter() - t0

    metrics = compute_metrics(labels, preds, classes)
    cm = np.asarray(metrics["confusion_matrix"])
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top_conf = [{"true": classes[i], "predicted": classes[j], "count": int(off[i, j])}
                for i, j in zip(*np.unravel_index(np.argsort(off, axis=None)[::-1][:10], off.shape)) if off[i, j] > 0]

    # GPU latency only when the evaluation itself ran on the GPU (so a --device cpu smoke run never touches
    # GPU memory, e.g. while a training job is using it).
    latency = {"gpu_batch1": measure_latency(fn, model, info["image_size"], "cuda")} if device.type == "cuda" else {}
    latency["cpu_batch1"] = measure_latency(fn, model, info["image_size"], "cpu")

    out_dir = REPORT_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    # per-image predictions, so every reported metric can be recomputed independently (ml/evaluation/audit_results.py)
    with open(out_dir / "predictions.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "true_index", "pred_index", "confidence"])
        for smp, pr, cf in zip(samples, preds, confs):
            w.writerow([smp.rel, smp.label, int(pr), f"{float(cf):.6f}"])
    plot_confusion_matrix(cm, classes, out_dir / "confusion_matrix.png",
                          title=f"{args.name}: test confusion matrix (row-normalised)")
    run_dir = Path(args.checkpoint).parent  # .../runs/<run>/best(.pt) -> the run directory
    training_summary = _read_json(run_dir / "training_summary.json")
    meta = info.get("meta") or {}
    provenance = args.provenance or meta.get("weights_source") or training_summary.get("weights_source")
    if not provenance and meta.get("base_checkpoint"):
        provenance = (f"fine-tuned in this project (ml/vit/train_vit.py) from the pre-trained "
                      f"{meta['base_checkpoint']}; new 36-class head")
    if not provenance:
        provenance = "provenance not recorded for this checkpoint"
    report = {
        "name": args.name, "model": args.model, "partial": bool(args.limit),
        "checkpoint": str(Path(args.checkpoint).resolve().relative_to(PROJECT_ROOT)) if Path(args.checkpoint).resolve().is_relative_to(PROJECT_ROOT) else str(args.checkpoint),
        "checkpoint_sha256": info["artifact_hash"],
        "provenance": provenance,
        "split": "test (held-out; never used for training or checkpoint selection)",
        "n_test_images": metrics["n_samples"], "accuracy": metrics["accuracy"],
        "test_paths_sha256": hashlib.sha256("\n".join(x.rel for x in samples).encode()).hexdigest(),
        "macro": metrics["macro"], "weighted": metrics["weighted"],
        "per_class": metrics["per_class"], "confusion_matrix": metrics["confusion_matrix"],
        "top_confusions": top_conf,
        "mean_confidence_correct": float(confs[preds == labels].mean()) if (preds == labels).any() else None,
        "mean_confidence_wrong": float(confs[preds != labels].mean()) if (preds != labels).any() else None,
        "parameters": info["params"], "model_size_mb": _dir_or_file_size_mb(args.checkpoint),
        "latency_ms": latency, "evaluation_seconds": eval_seconds,
        "evaluation_device": str(device), "torch": torch.__version__,
        "training": {k: training_summary.get(k) for k in (
            "epochs_planned", "epochs_completed", "total_training_wall_clock_seconds", "best_epoch", "best_val_acc",
            "train_images", "effective_batch_size", "mixed_precision_fp16", "base_checkpoint", "weights_source",
            "stop_reason")} if training_summary else None,
    }
    json.dump(report, open(out_dir / "metrics.json", "w", encoding="utf-8"), indent=2)
    print(f"accuracy={report['accuracy']:.4f} macroF1={report['macro']['f1']:.4f} weightedF1={report['weighted']['f1']:.4f} "
          f"eval={eval_seconds:.0f}s  -> {out_dir / 'metrics.json'}")
    for k, v in latency.items():
        print(f"latency {k}: mean {v['mean_ms']:.1f} ms  p95 {v['p95_ms']:.1f} ms")


if __name__ == "__main__":
    main()
