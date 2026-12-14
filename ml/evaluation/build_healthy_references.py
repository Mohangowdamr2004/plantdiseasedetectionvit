"""
build_healthy_references.py
---------------------------
Selects ONE healthy reference photograph per crop for the healthy-vs-diseased comparison feature, and writes
backend/reference_images/<crop_key>.jpg + backend/reference_images/references.json.

A photograph is eligible only if ALL of the following hold (all read from files produced earlier, nothing is re-run):
  1. it is in the held-out test split of ml/data/manifest.csv,
  2. its dataset label is "<Crop>___healthy",
  3. every evaluated model (ViT-B/16, MobileNetV2, custom CNN and the legacy reference ViT) predicted that same healthy class
     for it (ml/reports/eval/*/predictions.csv).
Among eligible images the one with the highest *minimum* confidence over the three models trained in this project is chosen
(ties broken by path), so the rule is deterministic and involves no manual picking.

This is a "verified healthy EXAMPLE": the dataset says healthy and four independent classifiers agree. It is NOT a certified
disease-free plant, and it is a PlantVillage-style lab photograph, not a field photograph.
The image file is copied byte-for-byte (SHA-256 recorded); the dataset itself is not modified.
Crops with no healthy class in the dataset (Orange, Squash) get no reference and the API says so.

    python -m ml.evaluation.build_healthy_references
"""

import csv
import hashlib
import json
import shutil
from datetime import datetime

from ml.common.labels import crop_key
from ml.common.plantvillage_data import DEFAULT_DATASET, PROJECT_ROOT

EVAL = PROJECT_ROOT / "ml" / "reports" / "eval"
RUNS = {"vit": "vit_b16_v1", "mobilenetv2": "mnv2_v1", "cnn": "cnn_v1", "legacy_vit_reference": "legacy_vit_eval"}
TRAINED_HERE = ("vit", "mobilenetv2", "cnn")
OUT_DIR = PROJECT_ROOT / "backend" / "reference_images"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    classes = json.load(open(PROJECT_ROOT / "ml" / "data" / "class_mapping.json", encoding="utf-8"))["classes"]
    healthy = {c.split("___")[0]: i for i, c in enumerate(classes) if c.endswith("___healthy")}
    preds = {}
    for model, run in RUNS.items():
        with open(EVAL / run / "predictions.csv", encoding="utf-8", newline="") as fh:
            preds[model] = {r["path"]: (int(r["pred_index"]), float(r["confidence"])) for r in csv.DictReader(fh)}
    with open(PROJECT_ROOT / "ml" / "data" / "manifest.csv", encoding="utf-8", newline="") as fh:
        manifest = [r for r in csv.DictReader(fh) if r["split"] == "test"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    refs, skipped = {}, []
    for crop, idx in sorted(healthy.items()):
        best = None
        for row in manifest:
            if row["label"] != classes[idx]:
                continue
            rel = row["path"]
            if not all(preds[m].get(rel, (-1, 0))[0] == idx for m in RUNS):
                continue
            score = (min(preds[m][rel][1] for m in TRAINED_HERE), rel)
            if best is None or score > best[0]:
                best = (score, rel, row)
        if best is None:
            skipped.append(crop)
            continue
        (min_conf, rel), _, row = best
        src = DEFAULT_DATASET / rel
        key = crop_key(crop)
        dst = OUT_DIR / f"{key}.jpg"
        shutil.copyfile(src, dst)
        refs[key] = {
            "crop_key": key, "raw_crop": crop, "healthy_class": classes[idx], "file": f"{key}.jpg", "sha256": sha256(dst),
            "source_dataset_path": f"MP_dataset/{rel}", "dataset_split": "test", "dataset_label": row["label"],
            "model_predictions": {m: {"predicted_class": classes[preds[m][rel][0]], "confidence": round(preds[m][rel][1], 6)} for m in RUNS},
            "selection_rule": "highest minimum confidence over ViT-B/16, MobileNetV2 and the custom CNN among test images whose dataset "
                              "label is healthy and that all four evaluated models predicted as that healthy class",
            "min_confidence_over_trained_models": round(min_conf, 6),
        }
    doc = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "what_this_is": "Verified healthy EXAMPLES from the PlantVillage-style dataset (dataset label = healthy and four independent "
                        "classifiers agree). They are reference photographs for visual comparison, not the user's photo, not certified "
                        "disease-free plants, and not field photographs.",
        "crops_without_healthy_class": sorted({c.split("___")[0] for c in classes} - set(healthy)),
        "crops_without_eligible_image": skipped, "references": refs,
    }
    json.dump(doc, open(OUT_DIR / "references.json", "w", encoding="utf-8"), indent=2)
    print(f"{len(refs)} healthy references written to {OUT_DIR.relative_to(PROJECT_ROOT)}; "
          f"no healthy class: {doc['crops_without_healthy_class']}; no eligible image: {skipped}")


if __name__ == "__main__":
    main()
