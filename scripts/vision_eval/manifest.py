"""
The evaluation manifest: ONE row per photograph, with the ground truth and where it came from.

    image,truth,label_source,split,used_in_development,lighting,quality,background,orientation,multi_leaf,stage
    field/tomato_001.jpg,Tomato___Early_blight,expert_pathologist,heldout,no,low,sharp,field,upright,no,early
    field/rose_004.jpg,OUT_OF_SCOPE,expert_pathologist,heldout,no,good,sharp,plain,close_up,no,unknown

Rules (a photograph that breaks one is listed in the report as INELIGIBLE and is never used for a claim):
  * truth is one of the 36 Plantify classes or OUT_OF_SCOPE (a plant / condition Plantify does not cover; the right answer is to decline).
  * label_source says who verified the label, and must be one of ALLOWED_SOURCES. A label produced by a model (this project's ViT / MobileNetV2, OpenAI, any classifier or "pseudo-label")
    is not independent ground truth and is rejected.
  * split must be "heldout" and used_in_development must be "no": the photograph was never used to train, tune, calibrate, choose thresholds or write prompts.
  * condition tags are free text but the report groups by them: lighting (good|low|harsh|uneven), quality (sharp|blurry|low_res), background (plain|field|cluttered|hand), orientation
    (upright|angled|close_up|underside), multi_leaf (yes|no), stage (healthy|early|advanced|unknown).
"""

import csv
import hashlib
from pathlib import Path

from backend.services.knowledge_base import LABEL_TO_DOC
from scripts.vision_eval.metrics import OUT_OF_SCOPE

LABELS = set(LABEL_TO_DOC) | {OUT_OF_SCOPE}
ALLOWED_SOURCES = {"expert_pathologist", "laboratory_test", "extension_specialist", "dataset_annotation_verified", "grower_confirmed_by_expert"}
TAGS = ("lighting", "quality", "background", "orientation", "multi_leaf", "stage")
REQUIRED = ("image", "truth", "label_source", "split", "used_in_development")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    """-> (rows, problems). Every row carries `eligible` and `why_not`. Exact duplicates (same bytes) are dropped, so one photograph cannot be counted twice."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"the manifest lacks the column(s): {', '.join(missing)}")
        raw = list(reader)
    rows, problems, seen = [], [], {}
    for i, r in enumerate(raw, 2):
        why = []
        img = (path.parent / (r.get("image") or "").strip())
        truth = (r.get("truth") or "").strip()
        src = (r.get("label_source") or "").strip().lower()
        if not img.is_file():
            problems.append(f"line {i}: image not found: {r.get('image')}")
            continue
        if truth not in LABELS:
            why.append(f"truth {truth!r} is not one of the 36 classes or OUT_OF_SCOPE")
        if src not in ALLOWED_SOURCES:
            why.append(f"label_source {src!r} is not an independent source (allowed: {', '.join(sorted(ALLOWED_SOURCES))})")
        if (r.get("split") or "").strip().lower() != "heldout":
            why.append("split is not 'heldout'")
        if (r.get("used_in_development") or "").strip().lower() != "no":
            why.append("the photograph was (or may have been) used in development")
        digest = sha256_of(img)
        if digest in seen:
            problems.append(f"line {i}: duplicate of line {seen[digest]} (same bytes): dropped")
            continue
        seen[digest] = i
        rows.append({"path": str(img), "image": r["image"].strip(), "sha256": digest, "truth": truth, "label_source": src, "tags": {t: (r.get(t) or "").strip() or None for t in TAGS},
                     "eligible": not why, "why_not": why, "line": i})
    return rows, problems
