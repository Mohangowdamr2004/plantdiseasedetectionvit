"""
assign_splits.py  (Phase 2, stage B)
------------------------------------
Turns ml/realworld/data/manifest.csv into ml/realworld/data/splits.csv: de-duplicated, source-separated roles for every SUPPORTED real-world photograph.

Duplicate groups  union-find over (a) CLIP image-embedding cosine >= 0.98 (re-encoded / resized copies of one photograph), (b) identical PlantSeg source page.
                  (At the project's earlier 0.95 threshold transitive chaining merges unrelated plain-background leaves into components of >1,000 images.)
                  A group whose members carry DIFFERENT labels is a label conflict (the same photograph filed under two classes): the whole group is excluded.
Pair protection   after roles are assigned, an image whose DIRECT neighbour (cosine >= 0.95, the earlier project threshold) has a higher-precedence role
                  (test > val_policy > val_model > train) is excluded ("near_dup_of_<role>"), so no training / validation photograph is a near-duplicate of a test photograph.

Roles             Every group gets exactly ONE role, so a photograph and its near-duplicates never straddle two roles:
  test            groups that contain an image of an OFFICIAL / WHOLE-DATASET test source:
                    plantdoc_test (original split), plantseg (original `test` split), digigreen (never used for training), plantpathology2021 (`validation` shards).
                  Near-duplicates of those images that come from any other source are EXCLUDED (reason "dup_of_test"), not moved into the test set.
  other groups    (plantdoc_train, plantseg train/val, plantwild, plantpathology2021 train shard, plantdoc_extended) are assigned at random by group, stratified by label:
                    PlantWild and PlantDoc-Extended (no official test split): train 64 % / val_model 6 % / val_policy 12 % / test 18 %
                    all others                                                : train 78 % / val_model 8 % / val_policy 14 % / test 0 %
  val_model       early stopping / model selection      val_policy   temperature, calibration, verification thresholds (never used for training or model selection)
Within `test` only ONE image per duplicate group is kept (so duplicated photographs cannot inflate the score); in `train` at most 3 per group.

The role of an image is therefore decided by dataset provenance and duplicate group only -- never by what any model predicts.
    python -m ml.realworld.assign_splits
"""
import collections
import csv
import json
import random

import numpy as np
import torch

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.ood.plant_presence import PlantPresenceDetector
from PIL import Image

DATA = PROJECT_ROOT / "ml" / "realworld" / "data"
REPORT = PROJECT_ROOT / "ml" / "reports" / "realworld" / "split_report.json"
EMB = DATA / "clip_embeddings.npz"
DUP = 0.98          # group (transitive) threshold
DUP_PAIR = 0.95     # direct-neighbour protection threshold across roles
RANK = {"train": 0, "val_model": 1, "val_policy": 2, "test": 3}
TEST_SOURCE = lambda r: (r["dataset"] == "plantdoc_test" or r["dataset"] == "digigreen" or (r["dataset"] == "plantseg" and r["origin_split"] == "test")   # noqa: E731
                         or (r["dataset"] == "plantpathology2021" and r["origin_split"] == "validation"))
FRACTIONS = {"heldout_sources": {"train": .64, "val_model": .06, "val_policy": .12, "test": .18}, "other": {"train": .78, "val_model": .08, "val_policy": .14, "test": 0.0}}
MAX_PER_GROUP_TRAIN = 3


def embed(rows):
    if EMB.exists():
        d = np.load(EMB, allow_pickle=True)
        if list(d["paths"]) == [r["path"] for r in rows]:
            return d["emb"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det = PlantPresenceDetector(device)
    embs = []
    for i in range(0, len(rows), 64):
        imgs = []
        for r in rows[i:i + 64]:
            with Image.open(PROJECT_ROOT / r["path"]) as im:
                imgs.append(im.convert("RGB"))
        e, _ = det.embed_and_probs(imgs)
        embs.append(e)
        if (i // 64) % 40 == 0:
            print(f"  embedded {i + len(imgs)}/{len(rows)}", flush=True)
    emb = np.concatenate(embs).astype(np.float32)
    np.savez(EMB, paths=np.array([r["path"] for r in rows]), emb=emb)
    return emb


def groups_from(emb, rows):
    n = len(rows)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    X = torch.from_numpy(emb).cuda() if torch.cuda.is_available() else torch.from_numpy(emb)
    for i in range(0, n, 2048):
        sim = X[i:i + 2048] @ X.T
        ii, jj = torch.nonzero(sim >= DUP, as_tuple=True)
        for a, b in zip((ii + i).tolist(), jj.tolist()):
            if a < b:
                union(a, b)
    by_url = {}
    for k, r in enumerate(rows):
        if r["source_group"]:
            by_url.setdefault(r["source_group"], []).append(k)
    for ks in by_url.values():
        for k in ks[1:]:
            union(ks[0], k)
    return np.array([find(i) for i in range(n)])


def main():
    allrows = list(csv.DictReader(open(DATA / "manifest.csv", encoding="utf-8")))
    rows = [r for r in allrows if r["supported"] == "1" and r["label"]]
    print("supported labelled images:", len(rows), "of", len(allrows), flush=True)
    emb = embed(rows)
    gid = groups_from(emb, rows)
    members = collections.defaultdict(list)
    for k, g in enumerate(gid):
        members[int(g)].append(k)
    rng = random.Random(2026)
    role, reason = {}, {}
    n_conflict = n_multi = n_dup_of_test = 0
    # --- label conflicts
    conflict = set()
    for g, ks in members.items():
        if len({rows[k]["label"] for k in ks}) > 1:
            conflict.add(g)
            n_conflict += 1
    # --- group roles
    group_role = {}
    for g, ks in members.items():
        if g in conflict:
            group_role[g] = "excluded"
        elif any(TEST_SOURCE(rows[k]) for k in ks):
            group_role[g] = "test"
    # stratified-random roles for the remaining groups, per label
    per_label = collections.defaultdict(list)
    for g, ks in members.items():
        if g in group_role:
            continue
        lab = rows[ks[0]]["label"]
        heldout = any(rows[k]["dataset"] in ("plantwild", "plantdoc_extended") for k in ks)
        per_label[(lab, heldout)].append(g)
    for (lab, heldout), gs in per_label.items():
        gs.sort()
        rng.shuffle(gs)
        fr = FRACTIONS["heldout_sources" if heldout else "other"]
        n = len(gs)
        cut, start = {}, 0
        order = ["test", "val_policy", "val_model", "train"]
        for name in order[:-1]:
            c = int(round(fr[name] * n))
            cut[name] = gs[start:start + c]
            start += c
        cut["train"] = gs[start:]
        for name, lst in cut.items():
            for g in lst:
                group_role[g] = name
    # --- image roles, de-duplication
    out = []
    for g, ks in members.items():
        gr = group_role[g]
        ks = sorted(ks, key=lambda k: rows[k]["path"])
        if gr == "excluded":
            for k in ks:
                out.append((k, "excluded", "label_conflict_in_duplicate_group"))
            continue
        if gr == "test":
            keep = [k for k in ks if TEST_SOURCE(rows[k])]
            if not keep:
                keep = ks
            kept = keep[:1]
            for k in ks:
                if k in kept:
                    out.append((k, "test", ""))
                elif TEST_SOURCE(rows[k]):
                    out.append((k, "excluded", "duplicate_within_test"))
                else:
                    out.append((k, "excluded", "same_group_as_test_image"))
                    n_dup_of_test += 1
            continue
        cap = MAX_PER_GROUP_TRAIN if gr == "train" else 1
        for j, k in enumerate(ks):
            out.append((k, gr, "") if j < cap else (k, "excluded", "duplicate_within_group"))
    out.sort()
    # --- pair-level protection across roles (direct neighbours only; not transitive)
    role_of = {k: sp for k, sp, _ in out}
    rank = torch.tensor([RANK.get(role_of[k], -1) for k in range(len(rows))])
    X2 = torch.from_numpy(emb)
    if torch.cuda.is_available():
        X2, rank = X2.cuda(), rank.cuda()
    drop = {}
    for i in range(0, len(rows), 2048):
        sim = X2[i:i + 2048] @ X2.T
        hit = (sim >= DUP_PAIR) & (rank[None, :] > rank[i:i + 2048, None]) & (rank[i:i + 2048, None] >= 0)
        for a, b in torch.nonzero(hit, as_tuple=False).tolist():
            k = i + a
            drop[k] = max(drop.get(k, (-1, "")), (RANK.get(role_of[b], -1), f"near_dup_of_{role_of[b]}"))
    n_pair = 0
    new_out = []
    for k, sp, why in out:
        if k in drop and sp in RANK:
            new_out.append((k, "excluded", drop[k][1]))
            n_pair += 1
        else:
            new_out.append((k, sp, why))
    out = new_out
    # the same image file can be listed twice in a source's annotation table (DigiGreen): keep its first row only (roles above were computed on the unchanged row set)
    seen_paths, dedup = set(), []
    for k, sp, why in out:
        if rows[k]["path"] in seen_paths:
            continue
        seen_paths.add(rows[k]["path"])
        dedup.append((k, sp, why))
    n_listed_twice = len(out) - len(dedup)
    out = dedup
    info = {k: v for k, v in zip(range(len(rows)), rows)}
    with open(DATA / "splits.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "dataset", "label", "split", "excluded_reason", "group_id", "origin_split", "license"])
        for k, sp, why in out:
            r = info[k]
            w.writerow([r["path"], r["dataset"], r["label"], sp, why, int(gid[k]), r["origin_split"], r["license"]])
    classes = json.load(open(PROJECT_ROOT / "ml/data/class_mapping.json", encoding="utf-8"))["classes"]
    cnt = collections.defaultdict(collections.Counter)
    ds_cnt = collections.defaultdict(collections.Counter)
    why_cnt = collections.Counter()
    for k, sp, why in out:
        cnt[sp][info[k]["label"]] += 1
        ds_cnt[info[k]["dataset"]][sp] += 1
        if why:
            why_cnt[why] += 1
    rep = {"images_supported_labelled": len(rows), "duplicate_group_threshold_cosine": DUP, "pair_protection_threshold_cosine": DUP_PAIR, "duplicate_groups": len(members),
           "groups_with_more_than_one_image": sum(len(v) > 1 for v in members.values()), "label_conflict_groups": n_conflict, "image_files_listed_twice_in_source_annotations": n_listed_twice,
           "excluded_reasons": dict(why_cnt),
           "per_split_total": {s: sum(c.values()) for s, c in cnt.items()},
           "per_split_per_class": {s: {c: cnt[s].get(c, 0) for c in classes} for s in cnt},
           "per_dataset_per_split": {d: dict(c) for d, c in ds_cnt.items()},
           "classes_without_real_world_test_images": [c for c in classes if cnt["test"].get(c, 0) == 0],
           "classes_with_fewer_than_20_test_images": {c: cnt["test"].get(c, 0) for c in classes if 0 < cnt["test"].get(c, 0) < 20},
           "classes_without_real_world_train_images": [c for c in classes if cnt["train"].get(c, 0) == 0]}
    REPORT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("duplicate_groups", "groups_with_more_than_one_image", "label_conflict_groups", "excluded_reasons", "per_split_total",
                                           "per_dataset_per_split", "classes_without_real_world_test_images", "classes_with_fewer_than_20_test_images",
                                           "classes_without_real_world_train_images")}, indent=1))


if __name__ == "__main__":
    main()
