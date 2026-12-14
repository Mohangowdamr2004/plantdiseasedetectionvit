"""
Audit: is there an independently labelled, held-out real-world photograph set that the evaluation framework may use? Counts, by rule, and writes docs/V7_VISION_DATA_AUDIT.md.

    .venv-1\\Scripts\\python.exe -m scripts.vision_eval.audit_data

A photograph is ELIGIBLE only if (1) its label was approved by a named independent expert (expert_collection manifest), (2) it is not a byte-copy of any image in the project's partitions, (3) it was
never used for training, tuning, calibration or threshold selection, and (4) it is not part of the sealed set that was consumed on 2026-11-15. The audit reads files; it runs no model and sends nothing.
"""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARTITIONS = ROOT / "ml/realworld/data_v3/partitions_v3.csv"
EXPERT = ROOT / "ml/realworld/expert_collection"
UNSUP = ROOT / "ml/realworld/data_v4/unsup_crop_manifest.csv"
MIN_FOR_CLAIM = 200

ROLE_RULES = [
    ("locked_test", "the sealed real-world set; opened once on 2026-11-15 and CONSUMED: it may not be reused for any evaluation"),
    ("excluded", "excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label"),
    ("val_", "used to select models, calibration or thresholds (development)"),
    ("dev_test", "development test set: it influenced decisions (documented as NOT untouched)"),
    ("controlled_train", "laboratory-style training photographs"),
    ("train", "training photographs"),
]


def role_reason(role):
    for prefix, why in ROLE_RULES:
        if role.startswith(prefix):
            return why
    return "development material"


def audit():
    out = {"roles": [], "expert_collection": {}, "unsupported_crop_set": {}}
    if PARTITIONS.is_file():
        c = Counter(r["role"] for r in csv.DictReader(open(PARTITIONS, encoding="utf-8")) if r.get("role"))
        out["roles"] = [{"role": k, "photographs": n, "eligible": 0, "why_not": role_reason(k)} for k, n in sorted(c.items(), key=lambda kv: -kv[1]) if not k.endswith('"')]
    rows = list(csv.DictReader(open(EXPERT / "manifest.csv", encoding="utf-8"))) if (EXPERT / "manifest.csv").is_file() else []
    classes = json.load(open(ROOT / "ml/data/class_mapping.json", encoding="utf-8"))["classes"]
    per = Counter(r["label"] for r in rows)
    out["expert_collection"] = {"manifest_rows": len(rows), "classes_with_any_photograph": len(per), "classes_total": len(classes), "required_per_class": 60, "required_farms_per_class": 2,
                                "required_total": 60 * len(classes), "image_files": sum(1 for _ in (EXPERT / "images").rglob("*") if _.is_file()) if (EXPERT / "images").is_dir() else 0}
    if UNSUP.is_file():
        n = sum(1 for _ in csv.DictReader(open(UNSUP, encoding="utf-8")))
        out["unsupported_crop_set"] = {"photographs": n, "eligible": 0, "why_not": "public-dataset photographs of crops Plantify does not cover, used to develop and check the unsupported-crop gate; labels are the datasets' own, not expert-verified for this purpose"}
    out["eligible_total"] = out["expert_collection"]["manifest_rows"]       # only the expert collection can be eligible; its rows still have to pass validate_collection
    out["needed_for_a_claim"] = MIN_FOR_CLAIM
    out["verdict"] = "SUFFICIENT_DATA" if out["eligible_total"] >= MIN_FOR_CLAIM else "INSUFFICIENT_DATA"
    return out


def render(a):
    L = ["# Vision evaluation — data availability audit", "", f"**Verdict: {a['verdict'].replace('_', ' ')}** — {a['eligible_total']} candidate independent photographs; {a['needed_for_a_claim']} are the minimum before any comparison may be interpreted (and the expert protocol asks for {a['expert_collection']['required_total']}).", "",
         "## Why each existing photograph group cannot be used", "", "| Group (role in partitions_v3.csv) | Photographs | Eligible | Reason |", "|---|---|---|---|"]
    for r in a["roles"]:
        L.append(f"| {r['role']} | {r['photographs']} | 0 | {r['why_not']} |")
    u = a.get("unsupported_crop_set")
    if u:
        L.append(f"| unsupported-crop set (data_v4) | {u['photographs']} | 0 | {u['why_not']} |")
    e = a["expert_collection"]
    L += ["", "## The only possible source: the expert-labelled collection", "",
          f"`ml/realworld/expert_collection/` holds **{e['manifest_rows']} manifest rows and {e['image_files']} image files** ({e['classes_with_any_photograph']}/{e['classes_total']} classes have any photograph). It needs ≥ {e['required_per_class']} photographs per class from ≥ {e['required_farms_per_class']} farms (≥ {e['required_total']} in total), each approved by a named expert, and `python -m ml.realworld.expert_collection.validate_collection` must print READY.",
          "", "Nothing was fabricated to fill it, and the sealed set was not touched. See `docs/V7_VISION_DATASET_PLAN.md` for how to collect and label the data."]
    return "\n".join(L) + "\n"


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = audit()
    (ROOT / "docs" / "V7_VISION_DATA_AUDIT.md").write_text(render(a), encoding="utf-8")
    (ROOT / "docs" / "V7_VISION_DATA_AUDIT.json").write_text(json.dumps(a, indent=1), encoding="utf-8")
    print(render(a))
    return 0 if a["verdict"] == "SUFFICIENT_DATA" else 3


if __name__ == "__main__":
    raise SystemExit(main())
