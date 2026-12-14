"""
audit_dataset.py
----------------
Read-only integrity audit of MP_dataset/ against ml/data/manifest.csv.
Complements validate_split.py (which checks split leakage) with checks on the
pixels and bytes themselves:

  1. every manifest path exists; files on disk that are NOT in the manifest are
     listed with the reason they were excluded (so exclusions are documented)
  2. every manifest image fully decodes (PIL verify + load) and is RGB-convertible
  3. exact byte-duplicates (SHA-256), within a split and ACROSS splits / classes
  4. per-class, per-split counts and class-imbalance ratio

Nothing in the dataset or manifest is modified. Output:
  ml/reports/dataset_audit.json   (machine readable)

Usage (project root):
    .venv-plantify\\Scripts\\python.exe ml\\data\\audit_dataset.py
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def check_one(path):
    """Returns (sha256, error_or_None, (w, h))."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while block := fh.read(1 << 20):
                h.update(block)
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            size = im.size
            im.convert("RGB")
        return h.hexdigest(), None, size
    except Exception as exc:  # noqa: BLE001 - audit must never crash on a bad file
        return None, f"{type(exc).__name__}: {exc}", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="MP_dataset")
    ap.add_argument("--manifest", default="ml/data/manifest.csv")
    ap.add_argument("--report", default="ml/reports/dataset_audit.json")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = Path(args.dataset)
    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    in_manifest = {r["path"] for r in rows}

    on_disk = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    not_in_manifest = sorted(on_disk - in_manifest)
    missing = sorted(in_manifest - on_disk)

    print(f"manifest rows={len(rows)} on-disk files={len(on_disk)} "
          f"missing={len(missing)} not_in_manifest={len(not_in_manifest)}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(check_one, [str(root / r["path"]) for r in rows], chunksize=32))

    unreadable = [(r["path"], res[1]) for r, res in zip(rows, results) if res[1]]
    sizes = Counter(res[2] for res in results if res[2])
    by_hash = defaultdict(list)
    for r, res in zip(rows, results):
        if res[0]:
            by_hash[res[0]].append(r)
    dup_groups = [v for v in by_hash.values() if len(v) > 1]
    dup_cross_split = [v for v in dup_groups if len({x["split"] for x in v}) > 1]
    dup_cross_class = [v for v in dup_groups if len({x["label"] for x in v}) > 1]

    counts = defaultdict(lambda: Counter())
    for r in rows:
        counts[r["label"]][r["split"]] += 1
    totals = {c: sum(v.values()) for c, v in counts.items()}
    imb = max(totals.values()) / min(totals.values())

    def reason(rel):
        ext = Path(rel).suffix.lower()
        if ext not in IMG_EXT:
            return "unsupported extension"
        return "not in manifest (excluded by prepare_plantvillage.py: corrupt/too small or non-PlantVillage filename)"

    report = {
        "manifest_rows": len(rows),
        "files_on_disk": len(on_disk),
        "missing_files": missing,
        "not_in_manifest": [{"path": p, "reason": reason(p)} for p in not_in_manifest],
        "unreadable": [{"path": p, "error": e} for p, e in unreadable],
        "image_size_distribution_top5": [{"size": list(s), "count": n} for s, n in sizes.most_common(5)],
        "exact_duplicate_groups": len(dup_groups),
        "exact_duplicate_groups_across_splits": len(dup_cross_split),
        "exact_duplicate_groups_across_classes": len(dup_cross_class),
        "exact_duplicate_examples": [[x["path"] + " [" + x["split"] + "]" for x in g] for g in dup_cross_split[:10]],
        "per_class_counts": {c: dict(v) for c, v in sorted(counts.items())},
        "class_imbalance_max_over_min": round(imb, 3),
        "split_totals": dict(Counter(r["split"] for r in rows)),
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.report, "w", encoding="utf-8"), indent=2)

    print(f"unreadable={len(unreadable)} exact_dup_groups={len(dup_groups)} "
          f"across_splits={len(dup_cross_split)} across_classes={len(dup_cross_class)} "
          f"imbalance={imb:.2f}x")
    print("not in manifest:", not_in_manifest)
    print("split totals:", report["split_totals"])
    print("top sizes:", report["image_size_distribution_top5"])
    sys.exit(0)


if __name__ == "__main__":
    main()
