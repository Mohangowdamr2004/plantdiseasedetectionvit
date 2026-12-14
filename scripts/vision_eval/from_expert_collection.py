"""
Builds the vision_eval manifest from the expert-labelled collection (ml/realworld/expert_collection) — the only source of independently verified, never-seen photographs.

    .venv-1\\Scripts\\python.exe -m scripts.vision_eval.from_expert_collection --out eval\\manifest.csv [--conditions conditions.csv] [--allow-partial]

By default it REFUSES unless the collection validator prints READY (>= 60 photographs per class from >= 2 farms, expert approval on every row, no byte-copy of any project image).
--allow-partial builds a PILOT manifest from the rows that pass the per-row checks; the report of such a run is still stamped NOT A CLAIM below 200 photographs.
Rows are never invented: a row without a named expert, qualification and date, from a training-source site, a duplicate or a byte-copy of a project image is skipped and listed.
label_source mapping: expert_qualification mentioning "laborator" -> laboratory_test; "extension" -> extension_specialist; otherwise expert_pathologist.
conditions.csv (optional): path,lighting,quality,background,orientation,multi_leaf,stage  — tags the photographer / expert recorded; unknown tags stay empty.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

from ml.realworld.expert_collection import validate_collection as V
from scripts.vision_eval.manifest import TAGS


def row_problems(r, known, seen):
    why = []
    for col in ("farm_or_site_id", "capture_date", "device", "expert_name", "expert_qualification", "expert_label_date"):
        if not (r.get(col) or "").strip():
            why.append(f"empty {col}")
    farm = (r.get("farm_or_site_id") or "").lower()
    if any(s in farm for s in V.TRAINING_SOURCES):
        why.append("site names a training data source")
    p = V.HERE / r["path"]
    if not p.is_file():
        return why + ["file missing"], None
    h = V.sha(p)
    if h in known:
        why.append("byte-identical to a project image (leakage)")
    if h in seen:
        why.append("duplicate inside the collection")
    return why, h


def source_of(qualification):
    q = (qualification or "").lower()
    return "laboratory_test" if "laborator" in q else "extension_specialist" if "extension" in q else "expert_pathologist"


def build(rows, conditions=None, known=frozenset(), out_dir=Path(".")):
    """-> (manifest rows, skipped [(path, why)])."""
    seen, out, skipped = {}, [], []
    classes = set(__import__("json").load(open(V.CLASS_MAP, encoding="utf-8"))["classes"])
    for r in rows:
        why, h = row_problems(r, known, seen)
        if r.get("label") not in classes:
            why.append("unknown class")
        if why:
            skipped.append((r.get("path"), "; ".join(why)))
            continue
        seen[h] = r["path"]
        tags = (conditions or {}).get(r["path"], {})
        out.append({"image": os.path.relpath(V.HERE / r["path"], out_dir).replace("\\", "/"), "truth": r["label"], "label_source": source_of(r["expert_qualification"]), "split": "heldout",
                    "used_in_development": "no", **{t: tags.get(t, "") for t in TAGS}})
    return out, skipped


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions")
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args(argv)
    if not a.allow_partial and V.validate() != 0:
        print("The expert collection is not READY: no evaluation manifest was written. (--allow-partial builds a clearly-marked pilot from the valid rows.)")
        return 1
    rows = list(csv.DictReader(open(V.MANIFEST, encoding="utf-8"))) if V.MANIFEST.exists() else []
    known = {r["sha256"] for r in csv.DictReader(open(V.PARTITIONS, encoding="utf-8")) if r.get("sha256")} if V.PARTITIONS.exists() else set()
    cond = {r["path"]: r for r in csv.DictReader(open(a.conditions, encoding="utf-8"))} if a.conditions else {}
    out_path = Path(a.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    man, skipped = build(rows, cond, known, out_path.parent)
    if not man:
        print("No valid expert-labelled photographs: nothing written.")
        return 1
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "truth", "label_source", "split", "used_in_development", *TAGS])
        w.writeheader()
        w.writerows(man)
    print(f"{len(man)} photographs written to {out_path}; {len(skipped)} skipped.")
    for p, why in skipped[:15]:
        print("  skipped", p, "-", why)
    return 0


if __name__ == "__main__":
    sys.exit(main())
