"""
extract_features.py
-------------------
Computes and caches (embedding, logits) for every classifier on every evaluation set. No training, no checkpoint is modified.

Sets
  train_sub   12,000 stratified images of the TRAIN split (seed 42) -- used only to fit class statistics of the OOD detectors
  val         the VALIDATION split (9,647)                            -- thresholds / temperature / method-level choices
  test        the held-out TEST split (9,645)                         -- final reporting only (loaded with allow_test=True here, in an
                                                                         evaluation script, like ml/evaluation/evaluate_model.py)
  ood         ml/ood/collection (unrelated images, dev/test halves)
  field       ml/ood/field (PlantDoc in-the-wild photographs of supported crops)
  extra       the 4 non-PlantVillage photographs of supported crops that sit in MP_dataset but outside the manifest

    python -m ml.ood.extract_features [--models vit mobilenetv2 cnn vit_legacy]
Writes ml/ood/features/<model>/<set>.npz
"""

import argparse
import csv
import random
import time

import numpy as np
import torch

from ml.common.plantvillage_data import DEFAULT_DATASET, PROJECT_ROOT, load_class_mapping, load_split
from ml.evaluation.evaluate_model import load_for_eval
from ml.ood.embedding import extract, make_transform

FEATURES = PROJECT_ROOT / "ml" / "ood" / "features"
MODELS = {  # name -> (kind, checkpoint)
    "vit": ("vit", "ml/vit/runs/vit_b16_v1/best"),
    "mobilenetv2": ("mobilenetv2", "ml/mobilenet/runs/mnv2_v1/best.pt"),
    "cnn": ("cnn", "ml/cnn/runs/cnn_v1/best.pt"),
    "vit_legacy": ("vit", "legacy_flask_app/models/trained_model"),
}
EXTRA = {  # photographs of supported crops that are in MP_dataset but excluded from the PlantVillage manifest (docs/DATASETS.md)
    "Cherry_(including_sour)___Powdery_mildew/WhatsApp Image 2026-09-18 at 9.59.50 PM.jpeg": "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___Powdery_mildew/cherry-mildewfig7.jpg": "Cherry_(including_sour)___Powdery_mildew",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)/OIP.webp": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)/mottled-dried-disease-damaged-grape-leaves-3CNN34F.jpg": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
}


def stratified_subset(samples, n, seed=42):
    rng = random.Random(seed)
    by = {}
    for s in samples:
        by.setdefault(s.label, []).append(s)
    per = n // len(by)
    out = []
    for lab in sorted(by):
        lst = by[lab]
        rng.shuffle(lst)
        out += lst[:per]
    return sorted(out, key=lambda s: s.rel)


def build_sets(class_to_index):
    train, _ = load_split("train")
    val, _ = load_split("val")
    test, _ = load_split("test", allow_test=True)
    train_sub = stratified_subset(train, 12000)
    out = {
        "train_sub": ([s.path for s in train_sub], [s.label for s in train_sub]),
        "val": ([s.path for s in val], [s.label for s in val]),
        "test": ([s.path for s in test], [s.label for s in test]),
    }
    ood = list(csv.DictReader(open(PROJECT_ROOT / "ml/ood/collection/manifest.csv", encoding="utf-8")))
    out["ood"] = ([str(PROJECT_ROOT / r["path"]) for r in ood], [-1] * len(ood))
    field = list(csv.DictReader(open(PROJECT_ROOT / "ml/ood/field/manifest.csv", encoding="utf-8")))
    out["field"] = ([str(PROJECT_ROOT / r["path"]) for r in field], [class_to_index.get(r["mapped_class"], -1) for r in field])
    extra = [(str(DEFAULT_DATASET / k), class_to_index[v]) for k, v in EXTRA.items()
             if (DEFAULT_DATASET / k).is_file() and (DEFAULT_DATASET / k).stat().st_size > 0]
    out["extra"] = ([p for p, _ in extra], [lab for _, lab in extra])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these sets")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    _, class_to_index = load_class_mapping()
    all_sets = build_sets(class_to_index)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in args.models:
        kind, ckpt = MODELS[name]
        fn, model, info = load_for_eval(kind, PROJECT_ROOT / ckpt, device)
        tf = make_transform(info["image_size"], info["mean"], info["std"])
        out_dir = FEATURES / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for set_name, (paths, labels) in all_sets.items():
            if args.only and set_name not in args.only:
                continue
            f = out_dir / f"{set_name}.npz"
            if f.exists():
                print(f"[{name}] {set_name}: cached", flush=True)
                continue
            t0 = time.time()
            feats, logits = extract(fn, model, paths, tf, device, args.batch_size, args.workers)
            np.savez(f, features=feats, logits=logits, labels=np.asarray(labels), paths=np.asarray(paths))
            print(f"[{name}] {set_name}: {len(paths)} images, feature dim {feats.shape[1]}, {time.time() - t0:.0f}s", flush=True)
        del model, fn
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
