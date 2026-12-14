"""
prepare_plantvillage.py
-----------------------
Phase 1 data pipeline for the PlantVillage-style dataset in MP_dataset/.

What it does (in order):
  1. Scans every class folder and records each image.
  2. Verifies that every file really decodes as an image (corruption scan) and
     records its size. Corrupt / unreadable files are excluded, not guessed at.
  3. Flags files that do not follow the PlantVillage naming convention
     (`<uuid>___<name>.<ext>`); these are stray, non-PlantVillage images and are
     excluded from training/evaluation (they are listed in the report).
  4. Groups files into "source-photo groups": the dataset contains rotated /
     flipped / jittered copies of the same photo that share the leading UUID.
  5. Computes a perceptual hash (dHash) per group and merges groups whose
     hashes are identical or nearly identical, so near-duplicate photos can never
     straddle two splits.
  6. Assigns whole groups to train / val / test (70 / 15 / 15 by image count,
     stratified per class, seeded) -- no group appears in more than one split.
  7. Writes manifest.csv, class_mapping.json and a dataset report (json + md).

Usage (from the project root):
    .venv-plantify\\Scripts\\python.exe ml\\data\\prepare_plantvillage.py
    ... --dataset MP_dataset --out ml\\data --seed 42

The test split is created here and must not be used for training or for any
hyper-parameter / checkpoint selection.
"""

import argparse
import csv
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
UUID_PREFIX = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}___")
# Some original PlantVillage files have no UUID, e.g. "RS_Rust 1563.JPG" (prefix + number).
PLAIN_PV_NAME = re.compile(r"^[A-Za-z]{2,6}[_.][A-Za-z_.]*\s?\d+")
AUG_SUFFIX = re.compile(r"_(90deg|180deg|270deg|flipLR|flipTB|new\w+?)$")
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MIN_DIMENSION = 64
HASH_SIDE = 16                       # 16x16 difference hash = 256 bits
HASH_BITS = HASH_SIDE * HASH_SIDE
# A first attempt with a 64-bit hash at distance<=2 produced FALSE merges between
# different leaves on uniform backgrounds (grape vs strawberry). 256 bits at <=6
# is far more discriminating; merging is still restricted to a single class.
HASH_DISTANCE_THRESHOLD = 6


# --------------------------------------------------------------------------- #
# per-file inspection
# --------------------------------------------------------------------------- #
def dhash(img: Image.Image) -> int:
    """256-bit difference hash: robust to resizing / mild JPEG re-compression."""
    small = img.convert("L").resize((HASH_SIDE + 1, HASH_SIDE), Image.Resampling.LANCZOS)
    px = list(small.getdata())
    w = HASH_SIDE + 1
    bits = 0
    for row in range(HASH_SIDE):
        for col in range(HASH_SIDE):
            bits = (bits << 1) | (1 if px[row * w + col] > px[row * w + col + 1] else 0)
    return bits


def inspect_file(args):
    cls, path = args
    rec = {"class": cls, "path": path, "ok": False, "reason": "", "width": 0, "height": 0, "hash": None}
    try:
        with Image.open(path) as im:
            im.verify()  # structural check
        with Image.open(path) as im:  # verify() invalidates the handle; reopen to fully decode
            im.draft("RGB", (256, 256))  # cheap JPEG decode
            im.load()
            rec["width"], rec["height"] = im.size
            if min(im.size) < MIN_DIMENSION:
                rec["reason"] = f"smaller than {MIN_DIMENSION}px"
                return rec
            rec["hash"] = dhash(im)
            rec["ok"] = True
    except Exception as exc:  # any decode failure = corrupt for our purposes
        rec["reason"] = f"unreadable: {type(exc).__name__}"
    return rec


# --------------------------------------------------------------------------- #
# grouping
# --------------------------------------------------------------------------- #
class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def popcount(x: int) -> int:
    return bin(x).count("1")


def find_near_duplicate_pairs(group_hashes, group_class, threshold, same_class):
    """
    group_hashes: {group_id: [hash, ...]}; group_class: {group_id: class}.
    Returns a set of (group_a, group_b, distance) whose images have hashes within
    `threshold` bits. Pigeonhole bucketing (HASH_BITS split in threshold+1 chunks
    => at least one chunk matches exactly when distance <= threshold).
    same_class=True  -> only pairs inside one class (used to MERGE leakage units)
    same_class=False -> only pairs across different classes (REPORT ONLY)
    Buckets above 400 entries are skipped as degenerate (e.g. blank images) and
    counted by the caller via the returned `skipped` value.
    """
    n_chunks = threshold + 1
    chunk_bits = HASH_BITS // n_chunks
    buckets = defaultdict(list)
    for gid, hashes in group_hashes.items():
        for h in set(hashes):
            for c in range(n_chunks):
                shift = c * chunk_bits
                width = chunk_bits if c < n_chunks - 1 else HASH_BITS - shift
                buckets[(c, (h >> shift) & ((1 << width) - 1))].append((gid, h))
    pairs, skipped = {}, 0
    for members in buckets.values():
        if len(members) < 2:
            continue
        if len(members) > 400:
            skipped += 1
            continue
        for i in range(len(members)):
            gi, hi = members[i]
            for j in range(i + 1, len(members)):
                gj, hj = members[j]
                if gi == gj:
                    continue
                if (group_class[gi] == group_class[gj]) != same_class:
                    continue
                d = popcount(hi ^ hj)
                if d <= threshold:
                    key = tuple(sorted((gi, gj)))
                    if key not in pairs or d < pairs[key]:
                        pairs[key] = d
    return pairs, skipped


# --------------------------------------------------------------------------- #
# splitting
# --------------------------------------------------------------------------- #
def split_class_groups(units, rng):
    """
    units: list of (unit_id, n_images) for ONE class.
    Greedy allocation of whole units to splits so that each split's image count
    approaches its target fraction. Deterministic given rng state.
    """
    units = units[:]
    rng.shuffle(units)
    total = sum(n for _, n in units)
    target = {s: total * f for s, f in SPLIT_FRACTIONS.items()}
    filled = {s: 0 for s in SPLIT_FRACTIONS}
    assignment = {}
    # Place larger units first so the small ones can fine-tune the balance.
    for uid, n in sorted(units, key=lambda u: -u[1]):
        # choose the split with the largest remaining deficit (relative to target)
        best = max(SPLIT_FRACTIONS, key=lambda s: (target[s] - filled[s]) / max(target[s], 1))
        assignment[uid] = best
        filled[best] += n
    return assignment


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="MP_dataset")
    ap.add_argument("--out", default="ml/data")
    ap.add_argument("--reports", default="ml/reports")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = Path(args.dataset).resolve()
    out = Path(args.out)
    reports = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        sys.exit(f"Dataset folder not found: {root}")

    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    jobs, skipped_ext = [], []
    for cls in classes:
        for f in sorted((root / cls).iterdir()):
            if not f.is_file():
                continue
            if f.suffix.lower() not in ALLOWED_EXT:
                skipped_ext.append(f"{cls}/{f.name}")
                continue
            jobs.append((cls, str(f)))
    print(f"[1/5] {len(classes)} classes, {len(jobs)} candidate images under {root}")

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        records = list(ex.map(inspect_file, jobs, chunksize=64))
    print(f"[2/5] integrity scan finished in {time.time() - t0:.0f}s")

    corrupt = [r for r in records if not r["ok"]]
    good = [r for r in records if r["ok"]]

    # naming convention -> source-photo group
    stray, kept = [], []
    for r in good:
        name = Path(r["path"]).name
        stem = Path(name).stem
        if UUID_PREFIX.match(name):
            gid = name.split("___", 1)[0].lower()
        elif PLAIN_PV_NAME.match(stem):
            base = stem
            while AUG_SUFFIX.search(base):  # strip stacked augmentation suffixes
                base = AUG_SUFFIX.sub("", base)
            gid = base.lower()
        else:
            stray.append(r)  # web downloads / phone photos that are not PlantVillage files
            continue
        r["rel"] = f"{r['class']}/{name}"
        r["group"] = f"{r['class']}|{gid}"
        kept.append(r)
    print(f"[3/5] kept {len(kept)}; corrupt/too-small {len(corrupt)}; non-PlantVillage names {len(stray)}")
    empty = sorted(set(classes) - {r["class"] for r in kept})
    if empty:
        sys.exit(f"ERROR: classes left with no usable images (check the filename rules): {empty}")

    # near-duplicate merging at group level (within a class: cross-class duplicates are
    # reported separately because they would be label noise, not just leakage)
    group_hashes = defaultdict(list)
    for r in kept:
        group_hashes[r["group"]].append(r["hash"])
    group_class = {r["group"]: r["class"] for r in kept}
    uf = UnionFind()
    for g in group_hashes:
        uf.find(g)
    same_pairs, skipped_same = find_near_duplicate_pairs(group_hashes, group_class, HASH_DISTANCE_THRESHOLD, True)
    for (ga, gb) in same_pairs:
        uf.union(ga, gb)
    for r in kept:
        r["unit"] = uf.find(r["group"])
    # Cross-class near-duplicates are NOT merged (units never span classes). They are
    # reported so they can be reviewed as possible label noise / cross-class leakage.
    cross_pairs, skipped_cross = find_near_duplicate_pairs(group_hashes, group_class, HASH_DISTANCE_THRESHOLD, False)
    cross_class_pairs = [
        {"a": a, "b": b, "distance_bits": d} for (a, b), d in sorted(cross_pairs.items(), key=lambda kv: kv[1])
    ]
    merges = len(same_pairs)
    n_units = len({r["unit"] for r in kept})
    unit_classes = defaultdict(set)
    for r in kept:
        unit_classes[r["unit"]].add(r["class"])
    assert all(len(c) == 1 for c in unit_classes.values()), "a leakage unit spans more than one class"
    print(f"[4/5] {len(group_hashes)} source-photo groups -> {n_units} leakage units "
          f"({merges} within-class near-duplicate pairs merged; {len(cross_class_pairs)} cross-class near-duplicate "
          f"pairs reported; skipped degenerate buckets: {skipped_same}+{skipped_cross})")

    # split
    rng = random.Random(args.seed)
    unit_assignment = {}
    by_class_units = defaultdict(Counter)
    for r in kept:
        by_class_units[r["class"]][r["unit"]] += 1
    for cls in classes:
        units = list(by_class_units[cls].items())
        if units:
            unit_assignment.update(split_class_groups(units, rng))
    for r in kept:
        r["split"] = unit_assignment[r["unit"]]

    # ---- leakage assertions -------------------------------------------------
    unit_splits = defaultdict(set)
    for r in kept:
        unit_splits[r["unit"]].add(r["split"])
    leaking = [u for u, s in unit_splits.items() if len(s) > 1]
    assert not leaking, f"{len(leaking)} units appear in more than one split"
    path_splits = defaultdict(set)
    for r in kept:
        path_splits[r["rel"]].add(r["split"])
    assert all(len(s) == 1 for s in path_splits.values())

    # ---- outputs ------------------------------------------------------------
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "group", "split"])
        for r in sorted(kept, key=lambda x: x["rel"]):
            w.writerow([r["rel"], r["class"], r["unit"], r["split"]])

    kept_classes = sorted({r["class"] for r in kept})
    class_mapping = {"classes": kept_classes, "class_to_index": {c: i for i, c in enumerate(kept_classes)}}
    with open(out / "class_mapping.json", "w", encoding="utf-8") as fh:
        json.dump(class_mapping, fh, indent=2, ensure_ascii=False)

    per_class = {c: Counter() for c in kept_classes}
    for r in kept:
        per_class[r["class"]][r["split"]] += 1
    totals = Counter(r["split"] for r in kept)
    sizes = Counter((r["width"], r["height"]) for r in kept)
    sizes_top = [{"size": f"{w}x{h}", "count": n} for (w, h), n in sizes.most_common(5)]
    counts_all = {c: sum(v.values()) for c, v in per_class.items()}
    imbalance = max(counts_all.values()) / max(1, min(counts_all.values()))

    report = {
        "dataset_root_name": root.name,
        "seed": args.seed,
        "classes": len(kept_classes),
        "images_scanned": len(jobs),
        "images_kept": len(kept),
        "unsupported_extension_files": skipped_ext,
        "corrupt_or_too_small": [{"file": Path(r["path"]).relative_to(root).as_posix(), "reason": r["reason"]} for r in corrupt],
        "excluded_non_plantvillage_names": [Path(r["path"]).relative_to(root).as_posix() for r in stray],
        "source_photo_groups": len(group_hashes),
        "leakage_units_after_near_duplicate_merge": len(set(r["unit"] for r in kept)),
        "within_class_near_duplicate_pairs_merged": merges,
        "hash": f"{HASH_BITS}-bit dHash, merge threshold <= {HASH_DISTANCE_THRESHOLD} bits",
        "cross_class_near_duplicate_pairs_reported_not_merged": cross_class_pairs[:100],
        "cross_class_near_duplicate_pair_count": len(cross_class_pairs),
        "degenerate_hash_buckets_skipped": skipped_same + skipped_cross,
        "split_totals": dict(totals),
        "split_fractions_actual": {s: round(n / len(kept), 4) for s, n in totals.items()},
        "per_class_counts": {c: dict(v) for c, v in per_class.items()},
        "class_imbalance_ratio_max_over_min": round(imbalance, 2),
        "most_common_image_sizes": sizes_top,
        "leakage_check": "passed: no leakage unit appears in more than one split",
        "limitations": [
            "dHash near-duplicate merging does not detect rotated/flipped duplicates across DIFFERENT source photos.",
            "PlantVillage images are lab-background leaf photos; test accuracy will overstate field performance.",
        ],
    }
    with open(reports / "dataset_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    lines = [
        "# PlantVillage dataset report", "",
        f"- Classes: **{report['classes']}**; images scanned: {report['images_scanned']}; kept: **{report['images_kept']}**",
        f"- Corrupt / too small: {len(corrupt)}; non-PlantVillage names excluded: {len(stray)}; unsupported extension: {len(skipped_ext)}",
        f"- Source-photo groups: {report['source_photo_groups']} -> leakage units after within-class near-duplicate merge: {report['leakage_units_after_near_duplicate_merge']}",
        f"- Cross-class near-duplicate pairs (reported, not merged): {report['cross_class_near_duplicate_pair_count']}",
        f"- Split (images): " + ", ".join(f"{s}={totals[s]} ({totals[s] / len(kept):.1%})" for s in ("train", "val", "test")),
        f"- Class imbalance (max/min images per class): {report['class_imbalance_ratio_max_over_min']}x",
        f"- Leakage check: {report['leakage_check']}", "",
        "| class | train | val | test |", "|---|---:|---:|---:|",
    ]
    for c in kept_classes:
        v = per_class[c]
        lines.append(f"| {c} | {v['train']} | {v['val']} | {v['test']} |")
    (reports / "dataset_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[5/5] wrote manifest.csv, class_mapping.json, dataset_report.{json,md}")
    print("split totals:", dict(totals))


if __name__ == "__main__":
    main()
