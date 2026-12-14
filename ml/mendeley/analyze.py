"""
analyze.py -- Stages 1c, 3, 4: archive statistics, duplicate / near-duplicate / augmentation-family analysis and the 36-class comparison, from the hash cache of ml/mendeley/hash_pass.py.
Read-only with respect to every project asset; writes only ml/reports/mendeley/audit.json.

Definitions (all measured on 64-bit perceptual hashes of a 32x32 grayscale DCT; `canon` = smallest hash over the 8 rotations / mirror images):
  exact      identical file bytes (SHA-256)
  near       canon Hamming distance <= 4 (not exact)           -> same photograph re-encoded / resized / flipped / rotated / lightly altered
  uncertain  canon Hamming 5..8                                -> may be the same photograph with a strong edit, or two similar-looking photographs (never counted as a duplicate)
  new        canon Hamming > 8 to everything else compared
The false-match rate of the near threshold is MEASURED: matches between images of DIFFERENT classes of the same archive cannot be true duplicates.
    python -m ml.mendeley.analyze
"""
import collections
import csv
import json
from pathlib import PurePosixPath

import numpy as np
import torch

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping

CACHE = PROJECT_ROOT / "ml" / "mendeley" / "cache"
OUT = PROJECT_ROOT / "ml" / "reports" / "mendeley" / "audit.json"
CLASSES, _ = load_class_mapping()
MEND_TO_CANON = {"Cherry___Powdery_mildew": "Cherry_(including_sour)___Powdery_mildew", "Cherry___healthy": "Cherry_(including_sour)___healthy",
                 "Corn___Cercospora_leaf_spot Gray_leaf_spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn___Common_rust": "Corn_(maize)___Common_rust_",
                 "Corn___Northern_Leaf_Blight": "Corn_(maize)___Northern_Leaf_Blight", "Corn___healthy": "Corn_(maize)___healthy"}
EXTRA = ["Apple___Apple_scab", "Apple___Black_rot", "Background_without_leaves"]
NEAR, UNC = 4, 8
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(name):
    d = np.load(CACHE / f"{name}.npz")
    return {k: d[k] for k in d.files}


def bits(h):
    """uint64 array -> +-1 float matrix [N, 64]."""
    b = np.unpackbits(h.astype(">u8").view(np.uint8).reshape(-1, 8), axis=1).astype(np.float32)
    return b * 2 - 1


def nearest(q, r, same=False, chunk=1024):
    """Hamming distance to the nearest reference (min over references; self excluded when same=True). -> (dist [Nq] int, index [Nq] int)."""
    R = torch.from_numpy(bits(r)).to(DEV)
    Q = bits(q)
    dist, idx = np.zeros(len(q), np.int16), np.zeros(len(q), np.int64)
    for i in range(0, len(q), chunk):
        x = torch.from_numpy(Q[i:i + chunk]).to(DEV)
        h = (64 - x @ R.T) / 2
        if same:
            h[torch.arange(len(x)), torch.arange(i, i + len(x))] = 99
        m, a = h.min(1)
        dist[i:i + len(x)], idx[i:i + len(x)] = m.cpu().numpy(), a.cpu().numpy()
    return dist, idx


def cls_of(member, root_len=2):
    return PurePosixPath(member).parts[1]


def summarize_archive(d, name):
    ok = d["ok"].astype(bool)
    cls = np.array([cls_of(m) for m in d["member"]])
    dims = collections.Counter(zip(d["width"][ok].tolist(), d["height"][ok].tolist()))
    sha = collections.defaultdict(list)
    for i, s in enumerate(d["sha256"]):
        if s:
            sha[s].append(i)
    dup_groups = [v for v in sha.values() if len(v) > 1]
    cross = [v for v in dup_groups if len({cls[i] for i in v}) > 1]
    odd = [(m, str(f), int(w), int(h)) for m, f, w, h in zip(d["member"], d["fmt"], d["width"], d["height"]) if not str(m).lower().endswith(".jpg")]
    return {"images": int(len(ok)), "unreadable": int((~ok).sum()), "classes": int(len(set(cls))), "per_class": dict(sorted(collections.Counter(cls).items())),
            "formats": dict(collections.Counter(d["fmt"][ok].tolist())), "color_modes": dict(collections.Counter(d["mode"][ok].tolist())), "dimensions_top": [(f"{w}x{h}", n) for (w, h), n in dims.most_common(6)],
            "n_distinct_dimensions": len(dims), "bytes_total": int(d["nbytes"].sum()), "mean_file_bytes": float(d["nbytes"][ok].mean()),
            "exact_duplicate_groups": len(dup_groups), "images_in_exact_duplicate_groups": int(sum(len(v) for v in dup_groups)), "extra_copies_to_drop": int(sum(len(v) - 1 for v in dup_groups)),
            "exact_duplicate_groups_spanning_classes": len(cross), "files_with_other_extension": odd[:10]}, cls, sha


def main():
    A, B, MP, RW = load("A"), load("B"), load("mp_dataset"), load("rw")
    rep = {"threshold_near_hamming": NEAR, "threshold_uncertain_hamming": UNC}
    sA, clsA, shaA = summarize_archive(A, "A")
    sB, clsB, shaB = summarize_archive(B, "B")
    rep["archive_A"], rep["archive_B"] = sA, sB
    # ---------------- within-archive near duplicates (self excluded) and cross-class false-match rate
    for key, d, cls in (("A", A, clsA), ("B", B, clsB)):
        dist, idx = nearest(d["phash_canon"], d["phash_canon"], same=True)
        near = dist <= NEAR
        cross = near & (cls[idx] != cls)
        rep[f"archive_{key}"]["within_near_duplicate_images"] = int(near.sum())
        rep[f"archive_{key}"]["within_near_pairs_to_a_DIFFERENT_class"] = int(cross.sum())
        rep[f"archive_{key}"]["within_uncertain_images"] = int(((dist > NEAR) & (dist <= UNC)).sum())
        d["_within_dist"], d["_within_idx"] = dist, idx
    # ---------------- A vs B
    shaA_set = set(A["sha256"].tolist())
    inA = np.array([s in shaA_set for s in B["sha256"]])
    shaB_set = set(B["sha256"].tolist())
    A_in_B = np.array([s in shaB_set for s in A["sha256"]])
    rep["A_vs_B"] = {"B_images_whose_bytes_are_in_A": int(inA.sum()), "A_images_whose_bytes_are_in_B": int(A_in_B.sum()), "B_only_images": int((~inA).sum()), "A_only_images": int((~A_in_B).sum()),
                     "same_class_names": sorted(set(clsA) ^ set(clsB)) == [], "class_sets_equal": sorted(set(clsA)) == sorted(set(clsB))}
    bonly = np.where(~inA)[0]
    dB, iB = nearest(B["phash_canon"][bonly], A["phash_canon"])
    same_cls = clsA[iB] == clsB[bonly]
    aug = (dB <= UNC)
    rep["A_vs_B"]["B_only_matched_to_an_A_image"] = {"hamming<=4": int((dB <= NEAR).sum()), "hamming_5_8": int(((dB > NEAR) & (dB <= UNC)).sum()), "no_A_match(>8)": int((dB > UNC).sum()),
                                                      "matched_A_image_in_same_class": int((aug & same_cls).sum())}
    rep["A_vs_B"]["B_only_per_class"] = {c: int((clsB[bonly] == c).sum()) for c in sorted(set(clsB)) if (clsB[bonly] == c).any()}
    rep["A_vs_B"]["B_only_unmatched_per_class"] = {c: int(((clsB[bonly] == c) & (dB > UNC)).sum()) for c in sorted(set(clsB)) if (clsB[bonly] == c).any()}
    rep["A_vs_B"]["B_only_hamming_histogram"] = {str(k): int(v) for k, v in zip(*np.unique(np.minimum(dB, 20), return_counts=True))}
    # ---------------- vs MP_dataset
    mp_rel = [str(PurePosixPath(str(m).replace("\\", "/")).relative_to(PurePosixPath(str(PROJECT_ROOT / "MP_dataset").replace("\\", "/")))) for m in MP["member"]]
    mp_cls = np.array([p.split("/")[0] for p in mp_rel])
    man = {r["path"]: r for r in csv.DictReader(open(PROJECT_ROOT / "ml/data/manifest.csv", encoding="utf-8"))}
    mp_split = np.array([man[p]["split"] if p in man else "not_in_manifest" for p in mp_rel])
    rep["mp_dataset"] = {"files": int(len(mp_rel)), "unreadable": [mp_rel[i] for i in np.where(~MP["ok"].astype(bool))[0]], "not_in_manifest": [p for p in mp_rel if p not in man],
                         "split_counts": dict(collections.Counter(mp_split.tolist()))}
    mp_ok = MP["ok"].astype(bool)
    mp_sha = {}
    for i, s in enumerate(MP["sha256"]):
        if s:
            mp_sha.setdefault(s, i)
    res = {}
    for key, d, cls in (("A", A, clsA), ("B", B, clsB)):
        ex = np.array([s in mp_sha for s in d["sha256"]])
        dist, idx = nearest(d["phash_canon"], MP["phash_canon"][mp_ok])
        okidx = np.where(mp_ok)[0]
        mp_i = okidx[idx]
        canon_cls = np.array([MEND_TO_CANON.get(c, c) for c in cls])
        near = (~ex) & (dist <= NEAR)
        unc = (~ex) & (dist > NEAR) & (dist <= UNC)
        res[key] = {"exact": ex, "near": near, "unc": unc, "mp_dist": dist, "mp_idx": mp_i, "mp_cls_same": mp_cls[mp_i] == canon_cls}
        rep[f"{key}_vs_MP_dataset"] = {"exact_sha256": int(ex.sum()), "near(<=4,not exact)": int(near.sum()), "uncertain(5-8)": int(unc.sum()), "new(>8)": int(((~ex) & (dist > UNC)).sum()),
                                       "near_or_exact_matches_with_a_DIFFERENT_class_folder": int(((ex | near) & ~res[key]["mp_cls_same"]).sum()),
                                       "matched_MP_split_counts": dict(collections.Counter(mp_split[mp_i][ex | near].tolist()))}
        # exact matches: use the sha-matched index (distance 0 says nothing about class)
        for i in np.where(ex)[0]:
            res[key]["mp_idx"][i] = mp_mp = mp_sha[d["sha256"][i]]
        rep[f"{key}_vs_MP_dataset"]["exact_matched_MP_split_counts"] = dict(collections.Counter(mp_split[res[key]['mp_idx'][ex]].tolist()))
    # ---------------- vs existing real-world photographs (ml/realworld/data), by role
    splits = {r["path"]: r for r in csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data/splits.csv", encoding="utf-8"))}
    rw_rel = [str(PurePosixPath(str(m).replace("\\", "/")).relative_to(PurePosixPath(str(PROJECT_ROOT).replace("\\", "/")))) for m in RW["member"]]
    rw_role = np.array([splits[p]["split"] if p in splits else "unsupported_or_unlabelled" for p in rw_rel])
    rw_ds = np.array([p.split("/")[3] if p.startswith("ml/") else "" for p in rw_rel])
    for key, d in (("A", A), ("B", B)):
        dist, idx = nearest(d["phash_canon"], RW["phash_canon"])
        ex_rw = np.array([s in set(RW["sha256"].tolist()) for s in d["sha256"]])
        hit = dist <= NEAR
        res[key]["rw_dist"], res[key]["rw_idx"] = dist, idx
        rep[f"{key}_vs_real_world_data"] = {"exact_sha256": int(ex_rw.sum()), "near(<=4)": int(hit.sum()), "uncertain(5-8)": int(((dist > NEAR) & (dist <= UNC)).sum()),
                                            "near_by_role_of_the_matched_real_world_image": dict(collections.Counter(rw_role[idx][hit].tolist())),
                                            "near_by_dataset_of_the_matched_real_world_image": dict(collections.Counter(rw_ds[idx][hit].tolist()))}
    rep["real_world_data_note"] = ("ml/realworld/data images are web/field photographs resized to <= 768 px while the Mendeley images are 256 x 256: a perceptual-hash match across such different "
                                   "resolutions is possible but not guaranteed, so 'no match' is not a proof of independence (the CLIP-embedding check of Stage 3b covers it).")
    # ---------------- per-class table
    train_counts = collections.Counter(mp_cls[mp_split == "train"].tolist())
    rw_train = collections.Counter(r["label"] for r in splits.values() if r["split"] == "train")
    table = {}
    for c in CLASSES + EXTRA:
        mend = c
        for k, v in MEND_TO_CANON.items():
            if v == c:
                mend = k
        a, b = clsA == mend, clsB == mend
        row = {"mendeley_folder": mend, "existing_MP_train": int(train_counts.get(c, 0)), "existing_real_world_train": int(rw_train.get(c, 0)),
               "A_images": int(a.sum()), "B_images": int(b.sum())}
        for key, m in (("A", a), ("B", b)):
            r = res[key]
            d = A if key == "A" else B
            okm = d["ok"].astype(bool)
            row[f"{key}_corrupt"] = int((m & ~okm).sum())
            row[f"{key}_exact_dup_of_MP_dataset"] = int((m & r["exact"]).sum())
            row[f"{key}_near_dup_of_MP_dataset"] = int((m & r["near"]).sum())
            row[f"{key}_uncertain_vs_MP_dataset"] = int((m & r["unc"]).sum())
            row[f"{key}_near_dup_of_real_world_data"] = int((m & (r["rw_dist"] <= NEAR)).sum())
            within = d["_within_dist"]
            row[f"{key}_within_archive_near_dup_or_extra_copy"] = int((m & (within <= NEAR)).sum())
        # B-only (augmented) accounting
        bo = np.zeros(len(B["member"]), bool)
        bo[bonly] = True
        mb = b & bo
        dd = np.full(len(B["member"]), 99)
        dd[bonly] = dB
        row["B_only_images"] = int(mb.sum())
        row["B_only_matched_to_A_image(<=8)"] = int((mb & (dd <= UNC)).sum())
        row["B_only_unmatched(>8)"] = int((mb & (dd > UNC)).sum())
        # genuinely new = readable, not exact/near/uncertain vs MP_dataset, not matched to a real-world image, and (for A) not an extra copy inside A
        rA = res["A"]
        newA = a & A["ok"].astype(bool) & ~rA["exact"] & ~rA["near"] & ~rA["unc"] & (rA["rw_dist"] > UNC)
        newA_unique = newA & (A["_within_dist"] > NEAR)
        row["A_new_unique_vs_existing(>8 to MP_dataset and real-world, no copy inside A)"] = int(newA_unique.sum())
        table[c] = row
    rep["per_class"] = table
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    np.savez(CACHE / "match_arrays.npz", **{f"{k}_{n}": v for k in ("A", "B") for n, v in res[k].items()}, B_only_idx=bonly, B_only_dist=dB, B_only_A_idx=iB,
             A_within_dist=A["_within_dist"], A_within_idx=A["_within_idx"], B_within_dist=B["_within_dist"], B_within_idx=B["_within_idx"], mp_split=mp_split, mp_cls=mp_cls, rw_role=rw_role)
    for k in ("archive_A", "archive_B", "A_vs_B", "A_vs_MP_dataset", "B_vs_MP_dataset", "A_vs_real_world_data", "B_vs_real_world_data"):
        print(k, json.dumps({kk: vv for kk, vv in rep[k].items() if not isinstance(vv, (list, dict)) or kk in ("B_only_matched_to_an_A_image", "matched_MP_split_counts", "exact_matched_MP_split_counts", "near_by_role_of_the_matched_real_world_image")}, default=str)[:900])


if __name__ == "__main__":
    main()
