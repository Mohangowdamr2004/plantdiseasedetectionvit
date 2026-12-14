"""
eval_dev.py -- direct evaluation of a checkpoint on the v3 DEVELOPMENT roles of ml/realworld/data_v3/partitions_v3.csv (final run, 2026-11-16).

  val_model   field validation used for epoch selection inside train_v3 (645 images)
  val_policy  used earlier to fit temperatures / tau (1,135 images)
  dev_test    2,263 real-world photographs, 32 classes; DEVELOPMENT data: it influenced earlier development, so it is NOT an independent test.
Reads ONLY the three roles listed in ROLES (asserted); the sealed set is never opened. Writes ml/reports/final_run/eval/<tag>.json (+ confusion matrix csv): accuracy with Wilson 95 % CI, macro precision / recall / F1,
per-class P/R/F1/support, per-source accuracy, both the full view and the flip-averaged view, evaluation time, peak VRAM and the minimum free RAM seen.

    python -m ml.realworld.v5.eval_dev --kind mobilenetv2 --checkpoint ml/mobilenet/runs/mnv2_rw_v3/best.pt --tag mnv2_rw_v3
"""
import argparse
import csv
import json
import math
import time

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.evaluation.evaluate_model import load_for_eval

PART = PROJECT_ROOT / "ml" / "realworld" / "data_v3" / "partitions_v3.csv"
OUT = PROJECT_ROOT / "ml" / "reports" / "final_run" / "eval"
ROLES = ("dev_test", "val_policy", "val_model")


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


class DS(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.tf(im.convert("RGB"))
        return x, torch.flip(x, dims=[2])


def free_ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2**30
    except Exception:       # noqa: BLE001
        return float("nan")


def metrics(y, p, nc, classes):
    cm = np.zeros((nc, nc), dtype=np.int64)
    for a, b in zip(y, p):
        cm[a, b] += 1
    tp = np.diag(cm).astype(float)
    sup = cm.sum(1)
    pred = cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(nc), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(nc), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(nc), where=(prec + rec) > 0)
    present = sup > 0                      # macro averages over the classes that occur in this set (the dev set has 32 of 36)
    n, k = int(sup.sum()), int(tp.sum())
    return cm, {"n": n, "accuracy": round(k / n, 4), "accuracy_ci95": wilson(k, n), "classes_present": int(present.sum()),
                "macro_precision": round(float(prec[present].mean()), 4), "macro_recall": round(float(rec[present].mean()), 4), "macro_f1": round(float(f1[present].mean()), 4),
                "per_class": {classes[i]: {"precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4), "f1": round(float(f1[i]), 4), "support": int(sup[i])}
                              for i in range(nc) if sup[i] > 0}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["vit", "mobilenetv2", "cnn"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    classes, c2i = load_class_mapping()
    nc = len(classes)
    rows = list(csv.DictReader(open(PART, encoding="utf-8")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fn, model, info = load_for_eval(a.kind, PROJECT_ROOT / a.checkpoint, device)
    assert list(info["classes"]) == list(classes), "class order differs from the canonical mapping"
    model.eval()
    tf = T.Compose([T.Resize((info["image_size"], info["image_size"]), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize(info["mean"], info["std"])])
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"tag": a.tag, "kind": a.kind, "checkpoint": a.checkpoint, "artifact_sha256": info["artifact_hash"], "sealed_set_read": False,
              "note": "development roles only; dev_test is NOT independent", "sets": {}}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    min_ram, t_all = free_ram_gb(), time.perf_counter()
    for role in ROLES:
        sel = [r for r in rows if r["role"] == role]
        assert all(r["role"] in ROLES for r in sel)
        paths = [str(PROJECT_ROOT / r["path"]) for r in sel]
        y = np.array([c2i[r["label"]] for r in sel])
        lg, lgf = [], []
        t0 = time.perf_counter()
        with torch.no_grad():
            for x, xf in DataLoader(DS(paths, tf), batch_size=a.batch_size, num_workers=a.workers):
                lg.append(fn(x.to(device)).float().cpu().numpy())
                lgf.append(fn(xf.to(device)).float().cpu().numpy())
                min_ram = min(min_ram, free_ram_gb())
        lg, lgf = np.concatenate(lg), np.concatenate(lgf)
        res = {}
        for view, z in (("full", lg), ("tta_flip", (lg + lgf) / 2)):
            cm, m = metrics(y, z.argmax(1), nc, classes)
            m["source_accuracy"] = {s: round(float((z.argmax(1)[[r["source"] == s for r in sel]] == y[[r["source"] == s for r in sel]]).mean()), 4) for s in sorted({r["source"] for r in sel})}
            res[view] = m
            if role == "dev_test":
                np.savetxt(OUT / f"{a.tag}__{view}__dev_test_confusion.csv", cm, fmt="%d", delimiter=",", header=",".join(classes), comments="")
        res["seconds"] = round(time.perf_counter() - t0, 1)
        result["sets"][role] = res
        print(f"{a.tag} {role}: n={len(sel)} full acc {res['full']['accuracy']:.4f} macroF1 {res['full']['macro_f1']:.4f} | flip acc {res['tta_flip']['accuracy']:.4f} macroF1 {res['tta_flip']['macro_f1']:.4f}", flush=True)
    result["eval_seconds"] = round(time.perf_counter() - t_all, 1)
    result["peak_vram_mib"] = int(torch.cuda.max_memory_allocated() // 2**20) if device.type == "cuda" else 0
    result["min_free_ram_gb"] = round(min_ram, 2)
    json.dump(result, open(OUT / f"{a.tag}.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
