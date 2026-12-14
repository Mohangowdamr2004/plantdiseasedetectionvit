"""
validate_split.py
-----------------
Independent audit of ml/data/manifest.csv. It does NOT reuse the generator's
leakage units: source-photo identity is re-derived from the filenames on disk,
and (optionally) perceptual hashes are recomputed from the pixels.

Checks
  1. manifest is well-formed; every file exists; no path listed twice
  2. the manifest classes == the dataset folders == class_mapping.json (all 36)
  3. every class is present in train, val AND test
  4. no `group` value (leakage unit) appears in more than one split
  5. no source photo (UUID, or base filename for UUID-less files) appears in more
     than one split -- checked within each class AND across classes
  6. per-class split proportions are close to 70/15/15
  7. (--hash-audit) no near-duplicate image pair (same hash rule as the
     generator) sits in two different splits

Exit code 0 = all checks passed, 1 = at least one failed.
Writes ml/reports/split_validation.json.

Usage (project root):
    .venv-plantify\\Scripts\\python.exe ml\\data\\validate_split.py --hash-audit
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_plantvillage import (  # noqa: E402  (shared definitions, not shared results)
    AUG_SUFFIX, HASH_BITS, HASH_DISTANCE_THRESHOLD, UUID_PREFIX, dhash, popcount,
)
from PIL import Image  # noqa: E402

TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
PROPORTION_TOLERANCE = 0.05  # absolute, per class (whole source-photo groups are indivisible)


def source_photo_key(name: str) -> str:
    """UUID prefix when present, else base filename with augmentation suffixes removed."""
    if UUID_PREFIX.match(name):
        return name.split("___", 1)[0].lower()
    stem = Path(name).stem
    while AUG_SUFFIX.search(stem):
        stem = AUG_SUFFIX.sub("", stem)
    return stem.lower()


def _hash_one(args):
    path, = args
    with Image.open(path) as im:
        im.draft("RGB", (256, 256))
        im.load()
        return dhash(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="MP_dataset")
    ap.add_argument("--manifest", default="ml/data/manifest.csv")
    ap.add_argument("--mapping", default="ml/data/class_mapping.json")
    ap.add_argument("--report", default="ml/reports/split_validation.json")
    ap.add_argument("--hash-audit", action="store_true", help="recompute pixel hashes (about 1-2 minutes)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = Path(args.dataset)
    results, failures = {}, []

    def check(name, ok, detail=""):
        results[name] = {"passed": bool(ok), "detail": detail}
        print(("PASS " if ok else "FAIL ") + name + (f" -- {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    check("manifest_columns", rows and set(rows[0]) == {"path", "label", "group", "split"}, f"{len(rows)} rows")
    check("splits_are_known", {r["split"] for r in rows} <= set(TARGET), str(sorted({r["split"] for r in rows})))

    paths = [r["path"] for r in rows]
    check("no_duplicate_paths", len(paths) == len(set(paths)))
    missing = [p for p in paths if not (root / p).is_file()]
    check("all_files_exist", not missing, f"{len(missing)} missing")
    check("label_matches_folder", all(r["path"].split("/", 1)[0] == r["label"] for r in rows))

    folder_classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    manifest_classes = sorted({r["label"] for r in rows})
    mapping = json.load(open(args.mapping, encoding="utf-8"))
    check("class_count_is_36", len(manifest_classes) == 36, f"manifest has {len(manifest_classes)}")
    check("manifest_classes_equal_folders", manifest_classes == folder_classes,
          f"folders={len(folder_classes)} manifest={len(manifest_classes)}")
    check("class_mapping_matches", mapping["classes"] == manifest_classes
          and mapping["class_to_index"] == {c: i for i, c in enumerate(manifest_classes)})

    per_class = defaultdict(lambda: defaultdict(int))
    for r in rows:
        per_class[r["label"]][r["split"]] += 1
    absent = [(c, s) for c in manifest_classes for s in TARGET if per_class[c][s] == 0]
    check("every_class_in_every_split", not absent, f"missing: {absent}" if absent else "")

    # 4. generator's own groups
    g_splits = defaultdict(set)
    for r in rows:
        g_splits[r["group"]].add(r["split"])
    bad_groups = [g for g, s in g_splits.items() if len(s) > 1]
    check("no_group_in_two_splits", not bad_groups, f"{len(bad_groups)} leaking groups")

    # 5. independently derived source-photo identity
    within, across = defaultdict(set), defaultdict(set)
    for r in rows:
        key = source_photo_key(Path(r["path"]).name)
        within[(r["label"], key)].add(r["split"])
        across[key].add(r["split"])
    leak_within = [k for k, s in within.items() if len(s) > 1]
    check("no_source_photo_in_two_splits_within_class", not leak_within,
          f"{len(within)} source photos checked, {len(leak_within)} leaking")
    leak_across = [k for k, s in across.items() if len(s) > 1]
    check("no_source_photo_in_two_splits_across_classes", not leak_across,
          f"{len(leak_across)} leaking" + (f": {leak_across[:5]}" if leak_across else ""))

    # 6. proportions
    worst, worst_cls = 0.0, None
    for c in manifest_classes:
        n = sum(per_class[c].values())
        for s, t in TARGET.items():
            dev = abs(per_class[c][s] / n - t)
            if dev > worst:
                worst, worst_cls = dev, c
    check("per_class_proportions_within_tolerance", worst <= PROPORTION_TOLERANCE,
          f"max deviation {worst:.3f} ({worst_cls}); tolerance {PROPORTION_TOLERANCE}")

    # 7. pixel-level near-duplicate audit across splits
    if args.hash_audit:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            hashes = list(ex.map(_hash_one, [(str(root / r["path"]),) for r in rows], chunksize=64))
        n_chunks = HASH_DISTANCE_THRESHOLD + 1
        chunk_bits = HASH_BITS // n_chunks
        buckets = defaultdict(list)
        for idx, h in enumerate(hashes):
            for c in range(n_chunks):
                shift = c * chunk_bits
                width = chunk_bits if c < n_chunks - 1 else HASH_BITS - shift
                buckets[(c, (h >> shift) & ((1 << width) - 1))].append(idx)
        cross_split_same_class, cross_split_other_class, skipped = set(), set(), 0
        for members in buckets.values():
            if len(members) < 2:
                continue
            if len(members) > 400:
                skipped += 1
                continue
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    if rows[a]["split"] == rows[b]["split"]:
                        continue
                    if popcount(hashes[a] ^ hashes[b]) <= HASH_DISTANCE_THRESHOLD:
                        pair = (rows[a]["path"], rows[b]["path"])
                        (cross_split_same_class if rows[a]["label"] == rows[b]["label"]
                         else cross_split_other_class).add(pair)
        check("no_near_duplicates_across_splits_same_class", not cross_split_same_class,
              f"{len(cross_split_same_class)} pairs; skipped degenerate buckets: {skipped}")
        # Informational: pairs of look-alike images with DIFFERENT labels in different splits.
        results["info_cross_class_lookalikes_across_splits"] = {
            "count": len(cross_split_other_class), "examples": sorted(cross_split_other_class)[:10]}
        print(f"INFO cross-class look-alike pairs in different splits: {len(cross_split_other_class)}")

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"all_passed": not failures, "failed": failures, "checks": results},
              open(args.report, "w", encoding="utf-8"), indent=2)
    print("\nRESULT:", "ALL CHECKS PASSED" if not failures else f"FAILED: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
