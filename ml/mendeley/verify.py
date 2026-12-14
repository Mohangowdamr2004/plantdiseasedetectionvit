"""
verify.py -- Stage 3c: candidate search (CLIP nearest neighbours) + geometric verification (ORB keypoints, ratio-test matches, RANSAC partial-affine inliers; the query is also tried mirrored)
of "is this the same original photograph (or an augmented copy of it)?".

Pool         A (55,448), B-only (B files whose bytes are not in A), MP_dataset (64,203), real-world data (20,022)
Queries      A images that are not byte-identical to an MP_dataset file, and all B-only images  (byte-identical images are settled by SHA-256)
Candidates   the K=8 most CLIP-similar pool images (self and byte-identical files excluded)
Calibration  POSITIVE controls: pairs of different files of the same MP_dataset family (manifest `group` = one original photograph and its augmentations)
             NEGATIVE controls: top-CLIP pairs of images of DIFFERENT classes (cannot be the same photograph). The inlier threshold T is the smallest value with ZERO negative-control
             pairs above it; its recall on the positive controls and the candidate-stage recall (is the true family member inside the top-K?) are reported.
    python -m ml.mendeley.verify
"""
import csv
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.mendeley.analyze import MEND_TO_CANON, load
from ml.mendeley.hash_pass import CACHE, tasks_for

OUT = PROJECT_ROOT / "ml" / "reports" / "mendeley" / "verify.json"
K = 8
_Z = {}
_ORB = None


def read(task):
    kind, loc, member = task
    if kind == "zip":
        z = _Z.get(loc) or _Z.setdefault(loc, zipfile.ZipFile(loc))
        data = z.read(member)
    else:
        data = Path(member).read_bytes()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)


def feats(g):
    global _ORB
    if _ORB is None:
        _ORB = cv2.ORB_create(nfeatures=600, fastThreshold=8)
    if max(g.shape) > 320:
        s = 320 / max(g.shape)
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return _ORB.detectAndCompute(g, None)


def inliers(k1, d1, k2, d2):
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = [m for m, n in (p for p in bf.knnMatch(d1, d2, k=2) if len(p) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 6:
        return 0
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    return int(mask.sum()) if mask is not None else 0


def pair_score(args):
    qt, ct = args
    try:
        gq, gc = read(qt), read(ct)
        kq, dq = feats(gq)
        kc, dc = feats(gc)
        s = inliers(kq, dq, kc, dc)
        kf, df = feats(cv2.flip(gq, 1))
        return max(s, inliers(kf, df, kc, dc))
    except Exception:  # noqa: BLE001 - an unreadable pair scores 0 and is counted
        return -1


def topk(Q, P, exclude_self_offset=None, k=K, chunk=2048):
    Pt = torch.from_numpy(P).cuda().half()
    idx, sim = [], []
    for i in range(0, len(Q), chunk):
        s = torch.from_numpy(Q[i:i + chunk]).cuda().half() @ Pt.T
        if exclude_self_offset is not None:
            rows = torch.arange(len(s))
            pos = exclude_self_offset[i:i + chunk]
            ok = pos >= 0
            s[rows[ok], torch.from_numpy(pos[ok]).cuda()] = -2
        v, a = s.topk(k + 2, dim=1)
        idx.append(a.cpu().numpy()), sim.append(v.float().cpu().numpy())
    return np.concatenate(idx), np.concatenate(sim)


def main():
    classes, _ = load_class_mapping()
    A, B, MP, RW = load("A"), load("B"), load("mp_dataset"), load("rw")
    m = np.load(CACHE / "match_arrays.npz")
    bonly = m["B_only_idx"]
    tA, tB, tMP, tRW = tasks_for("A"), tasks_for("B"), tasks_for("mp_dataset"), tasks_for("rw")
    eA, eBo, eMP, eRW = (np.load(CACHE / f"emb_{n}.npy") for n in ("A", "Bonly", "mp_dataset", "rw"))
    # pool = A | B-only | MP | RW
    pool_task = tA + [tB[i] for i in bonly] + tMP + tRW
    pool_emb = np.concatenate([eA, eBo, eMP, eRW])
    pool_src = np.array(["A"] * len(tA) + ["Bonly"] * len(bonly) + ["MP"] * len(tMP) + ["RW"] * len(tRW))
    pool_sha = np.concatenate([A["sha256"], B["sha256"][bonly], MP["sha256"], RW["sha256"]])
    cls_A = np.array([MEND_TO_CANON.get(PurePosixPath(x).parts[1], PurePosixPath(x).parts[1]) for x in A["member"]])
    cls_Bo = np.array([MEND_TO_CANON.get(PurePosixPath(B["member"][i]).parts[1], PurePosixPath(B["member"][i]).parts[1]) for i in bonly])
    man = {r["path"]: r for r in csv.DictReader(open(PROJECT_ROOT / "ml/data/manifest.csv", encoding="utf-8"))}
    root = str(PROJECT_ROOT / "MP_dataset").replace("\\", "/")
    mp_rel = [str(x).replace("\\", "/").replace(root + "/", "") for x in MP["member"]]
    cls_MP = np.array([p.split("/")[0] for p in mp_rel])
    grp_MP = np.array([man[p]["group"] if p in man else "" for p in mp_rel])
    rw_lab = {r["path"]: r["label"] for r in csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data/manifest.csv", encoding="utf-8"))}
    pr = str(PROJECT_ROOT).replace("\\", "/") + "/"
    cls_RW = np.array([rw_lab.get(str(x).replace("\\", "/").replace(pr, ""), "") for x in RW["member"]])
    pool_cls = np.concatenate([cls_A, cls_Bo, cls_MP, cls_RW])
    pool_grp = np.concatenate([[""] * (len(tA) + len(bonly)), grp_MP, [""] * len(tRW)])
    # queries
    mp_sha = set(MP["sha256"].tolist())
    qA = np.where(np.array([s not in mp_sha for s in A["sha256"]]))[0]
    qB = len(tA) + np.arange(len(bonly))
    queries = np.concatenate([qA, qB])
    print("queries", len(queries), "pool", len(pool_task), flush=True)
    # ---- calibration controls
    rng = np.random.default_rng(0)
    mp0 = len(tA) + len(bonly)
    fam = {}
    for j, g in enumerate(grp_MP):
        if g:
            fam.setdefault(g, []).append(mp0 + j)
    multi = [v for v in fam.values() if len(v) > 1]
    pos_pairs = []
    for v in rng.choice(len(multi), 1500, replace=False):
        a, b = rng.choice(multi[v], 2, replace=False)
        pos_pairs.append((int(a), int(b)))
    # negatives: nearest CLIP neighbour of a random MP image among images of a DIFFERENT class (labelled pool members only)
    labelled = np.where(pool_cls != "")[0]
    samp = rng.choice(labelled, 1500, replace=False)
    ci, cs = topk(pool_emb[samp], pool_emb, exclude_self_offset=samp, k=30)
    neg_pairs = []
    for r, q in enumerate(samp):
        for c in ci[r]:
            if pool_cls[c] != "" and pool_cls[c] != pool_cls[q] and pool_sha[c] != pool_sha[q]:
                neg_pairs.append((int(q), int(c)))
                break
    # candidate-stage recall on positives: is the family partner inside the top-K?
    pi, _ = topk(pool_emb[[a for a, _ in pos_pairs]], pool_emb, exclude_self_offset=np.array([a for a, _ in pos_pairs]), k=K)
    cand_recall = float(np.mean([b in set(pi[r][:K]) for r, (_, b) in enumerate(pos_pairs)]))
    with ProcessPoolExecutor(3) as ex:
        sp = np.array(list(ex.map(pair_score, [(pool_task[a], pool_task[b]) for a, b in pos_pairs], chunksize=32)))
        sn = np.array(list(ex.map(pair_score, [(pool_task[a], pool_task[b]) for a, b in neg_pairs], chunksize=32)))
    T = int(sn.max()) + 1
    cal = {"positive_pairs": len(sp), "negative_pairs": len(sn), "candidate_stage_recall_at_K": cand_recall, "K": K,
           "positive_inliers_percentiles(5,25,50,75)": np.percentile(sp, [5, 25, 50, 75]).tolist(), "negative_inliers_percentiles(50,95,99,100)": np.percentile(sn, [50, 95, 99, 100]).tolist(),
           "threshold_T(max negative + 1)": T, "positive_recall_at_T": float((sp >= T).mean()), "negatives_at_or_above_T": int((sn >= T).sum()), "unscorable_pairs": int((sp < 0).sum() + (sn < 0).sum())}
    print("calibration", json.dumps(cal), flush=True)
    # ---- queries
    own = np.where(np.isin(np.arange(len(pool_task)), queries), np.arange(len(pool_task)), -1)[queries]
    ci, cs = topk(pool_emb[queries], pool_emb, exclude_self_offset=own, k=K)
    pairs, meta = [], []
    for r, q in enumerate(queries):
        kept = 0
        for c, s in zip(ci[r], cs[r]):
            if c == q or pool_sha[c] == pool_sha[q]:
                continue
            pairs.append((pool_task[q], pool_task[c]))
            meta.append((r, int(c), float(s)))
            kept += 1
            if kept == K:
                break
    with ProcessPoolExecutor(3) as ex:
        sc = np.array(list(ex.map(pair_score, pairs, chunksize=64)))
    best = np.full(len(queries), -1)
    bestc = np.full(len(queries), -1)
    bests = np.zeros(len(queries))
    for (r, c, s), v in zip(meta, sc):
        if v > best[r]:
            best[r], bestc[r], bests[r] = v, c, s
    np.savez(CACHE / "verify_arrays.npz", queries=queries, best_inliers=best, best_cand=bestc, best_clip=bests, pool_src=pool_src, pool_cls=pool_cls, pool_grp=pool_grp, T=T, pos=sp, neg=sn)
    OUT.write_text(json.dumps({"calibration": cal, "n_queries": int(len(queries)), "n_pairs_scored": int(len(sc)), "unscorable": int((sc < 0).sum())}, indent=1), encoding="utf-8")
    print("done", len(queries), "queries;", "matched (inliers >= T):", int((best >= T).sum()), flush=True)


if __name__ == "__main__":
    main()
