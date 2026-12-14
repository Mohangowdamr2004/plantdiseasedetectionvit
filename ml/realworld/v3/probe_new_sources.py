"""
probe_new_sources.py  (Phase 1 / 3 audit)
-----------------------------------------
Scores EXISTING checkpoints (read only) on the newly ingested field sources (PlantCity / Portugal / GVLiD) that no model has been trained on.

Two purposes, kept separate in the report:
  1. an out-of-source generalisation measurement of the current models (these images were never used for training, validation or threshold selection);
  2. a label-mapping sanity check: if a source folder mapped to class X is predicted as X by almost no model, the mapping (or the photographs) must be reviewed
     BEFORE the images are used as ground truth.

It is NOT the locked test set (the sources were looked at while being ingested, and the result is used to decide how to partition); it is reported as
'source-disjoint development probe'. Preprocessing is identical to deployment (bilinear resize to the model's size, ToTensor, Normalize).

    python -m ml.realworld.v3.probe_new_sources --models vit_rw_v2 mobilenetv2_rw_v2 cnn_rw_v2 vit
"""
import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping

MANIFEST = PROJECT_ROOT / "ml" / "realworld" / "data_v3" / "new_sources_manifest.csv"
REGISTRY = json.load(open(PROJECT_ROOT / "backend" / "model_registry.json", encoding="utf-8"))["models"]
OUT = PROJECT_ROOT / "ml" / "reports" / "realworld_v3"


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load_model(key, device):
    spec = REGISTRY[key]
    path = PROJECT_ROOT / spec["path"]
    if spec["kind"] == "vit":
        from ml.vit.vit_model import load_vit
        model, proc, classes = load_vit(path, device=device, eager_attention=False)
        size, mean, std = proc.size["height"], list(proc.image_mean), list(proc.image_std)
        fn = lambda x: model(pixel_values=x).logits  # noqa: E731
    else:
        from ml.common.checkpoint import load_checkpoint
        model, info = load_checkpoint(path, device=device)
        classes, size, mean, std = info["classes"], info["image_size"], info["mean"], info["std"]
        fn = model
    model.eval()
    return fn, list(classes), size, mean, std


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, tf):
        self.rows, self.tf = rows, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(PROJECT_ROOT / self.rows[i]["path"]) as im:
            return self.tf(im.convert("RGB")), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["vit_rw_v2", "mobilenetv2_rw_v2", "cnn_rw_v2", "vit", "mobilenetv2", "cnn"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, c2i = load_class_mapping()
    rows = [r for r in csv.DictReader(open(MANIFEST, encoding="utf-8"))]
    print(f"{len(rows)} images, sources {Counter(r['source'] for r in rows)}")
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_images": len(rows), "meaning": "source-disjoint development probe on newly ingested field sources; NOT the locked test set",
              "models": {}}
    preds_all = {}
    for key in args.models:
        t0 = time.time()
        fn, mcls, size, mean, std = load_model(key, device)
        assert mcls == classes, f"class order mismatch for {key}"
        tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize(mean, std)])
        dl = torch.utils.data.DataLoader(DS(rows, tf), batch_size=args.batch_size, num_workers=args.workers)
        logits = np.zeros((len(rows), len(classes)), dtype=np.float32)
        with torch.no_grad():
            for x, idx in dl:
                logits[idx.numpy()] = fn(x.to(device)).float().cpu().numpy()
        pred = logits.argmax(1)
        y = np.array([c2i[r["label"]] for r in rows])
        preds_all[key] = (pred, logits)
        by_src = defaultdict(lambda: [0, 0])
        by_cls = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        conf = defaultdict(Counter)
        for r, p, t in zip(rows, pred, y):
            by_src[r["source"]][1] += 1
            by_src[r["source"]][0] += int(p == t)
            c = by_cls[r["source"]][r["label"]]
            c[1] += 1
            c[0] += int(p == t)
            if p != t:
                conf[(r["source"], r["label"])][classes[p]] += 1
        k, n = int((pred == y).sum()), len(y)
        report["models"][key] = {
            "accuracy": k / n, "ci95": wilson(k, n), "n": n,
            "by_source": {s: {"accuracy": a / m, "ci95": wilson(a, m), "n": m} for s, (a, m) in by_src.items()},
            "by_source_class": {s: {c: {"recall": a / m, "ci95": wilson(a, m), "n": m, "top_confusions": conf[(s, c)].most_common(3)} for c, (a, m) in d.items()} for s, d in by_cls.items()},
            "seconds": round(time.time() - t0, 1)}
        print(f"{key:20s} acc {k / n:.3f} CI {tuple(round(v, 3) for v in wilson(k, n))} | " + " ".join(f"{s}:{a / m:.3f}({m})" for s, (a, m) in by_src.items()), flush=True)
        del fn
        torch.cuda.empty_cache()
    with open(OUT / "new_sources_probe.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "source", "label"] + [f"{k}_pred" for k in preds_all] + [f"{k}_conf" for k in preds_all])
        for i, r in enumerate(rows):
            w.writerow([r["image_id"], r["source"], r["label"]] + [classes[preds_all[k][0][i]] for k in preds_all] +
                       [round(float(torch.softmax(torch.tensor(preds_all[k][1][i]), 0).max()), 4) for k in preds_all])
    with open(OUT / "new_sources_probe.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print("wrote", OUT / "new_sources_probe.json")


if __name__ == "__main__":
    main()
