"""
weak_classes.py (Priority 3) -- why are some classes weak? For ViT v3 on the corrected development set (v3_dev_test, NOT independent) plus val_policy:
per class: training images by domain (field / controlled), distinct field sources, support, recall, precision, F1, top confusions (and whether the confused class is the same crop), per-source recall
(a large spread between sources = domain shift), mean confidence of correct vs wrong predictions. Pure analysis of cached predictions: nothing is trained or tuned.
    python -m ml.realworld.v4.weak_classes --tag vit_v3
"""
import argparse
import csv
import collections
import json

import numpy as np

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.evaluate_models import CLASSES, CLS_CROP
from ml.realworld.v3 import evaluate_v3 as E

FOCUS = ["Grape___Black_rot", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Tomato___Tomato_mosaic_virus", "Tomato___Early_blight", "Tomato___Septoria_leaf_spot",
         "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Peach___Bacterial_spot", "Tomato___Target_Spot", "Tomato___Spider_mites Two-spotted_spider_mite"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="vit_v3")
    a = ap.parse_args()
    pol = json.load(open(E.REP / f"policy_{a.tag}.json"))
    train = collections.defaultdict(lambda: collections.Counter())
    srcs = collections.defaultdict(set)
    for r in csv.DictReader(open(E.PART, encoding="utf-8")):
        if r["role"] in ("train", "controlled_train"):
            train[r["label"]][("controlled" if r["role"] == "controlled_train" else "field")] += 1
            if r["role"] == "train":
                srcs[r["label"]].add(r["source"])
    d = E.load("v3_dev_test", pol["models"], pol["view"])
    P, conf, pred, st = E.states(d, pol["temperatures"], pol["tau"])
    y = d["y"]
    ds = np.array(d["dataset"])
    out = {}
    for ci, c in enumerate(CLASSES):
        m = y == ci
        n = int(m.sum())
        if n == 0:
            continue
        rec = float((pred[m] == ci).mean())
        pm = pred == ci
        prec = float((y[pm] == ci).mean()) if pm.sum() else None
        conf_c = collections.Counter(CLASSES[p] for p in pred[m & (pred != ci)]).most_common(3)
        same_crop = float(np.mean([CLS_CROP[p] == CLS_CROP[ci] for p in pred[m & (pred != ci)]])) if (m & (pred != ci)).sum() else None
        per_src = {s: {"n": int((m & (ds == s)).sum()), "recall": float((pred[m & (ds == s)] == ci).mean())} for s in sorted(set(ds[m])) if (m & (ds == s)).sum() >= 5}
        out[c] = {"train_field": train[c]["field"], "train_controlled": train[c]["controlled"], "train_field_sources": sorted(srcs[c]), "dev_test_n": n, "recall": rec, "precision": prec,
                  "top_confusions": conf_c, "errors_same_crop_share": same_crop, "recall_by_source": per_src,
                  "mean_conf_correct": float(conf[m & (pred == ci)].mean()) if (m & (pred == ci)).sum() else None, "mean_conf_wrong": float(conf[m & (pred != ci)].mean()) if (m & (pred != ci)).sum() else None}
    json.dump(out, open(PROJECT_ROOT / "ml" / "reports" / "realworld_v4" / f"weak_classes_{a.tag}.json", "w"), indent=1, default=float)
    print(f"{'class':50s} trainF/C src  n  recall prec | top confusions | per-source recall")
    order = sorted(out, key=lambda c: out[c]["recall"])
    for c in FOCUS + [c for c in order[:8] if c not in FOCUS]:
        if c not in out:
            print(f"{c[:50]:50s} no dev_test images"); continue
        o = out[c]
        print(f"{c[:50]:50s} {o['train_field']}/{o['train_controlled']} {len(o['train_field_sources'])}  {o['dev_test_n']:4d} {100*o['recall']:5.1f} {('%.1f' % (100*o['precision'])) if o['precision'] is not None else ' n/a'} | {[(k[:28], v) for k, v in o['top_confusions']]} | {{k: (v['n'], round(100*v['recall'])) for k, v in o['recall_by_source'].items()}}")


if __name__ == "__main__":
    main()
