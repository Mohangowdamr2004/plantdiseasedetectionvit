"""
mendeley_candidates.py  (Stage B, step 1: validation)
----------------------------------------------------
The 11,115 "no match found" images of Mendeley archive A (36 classes) are CANDIDATES, not verified independent photographs. Each candidate is searched deeper than in the audit:
  * 24 most CLIP-similar SAME-class images (archive A without itself, MP_dataset) + 4 most similar OTHER-class images (label-conflict check), each ORB / RANSAC verified (query also mirrored)
  * verified >= 25 inliers, uncertain 13..24, no match <= 12      (thresholds calibrated in the Mendeley audit: ml/reports/mendeley/calibration_best8.json)
Outcome per candidate (first applicable):
  excluded_verified_copy_of_MP_dataset(train|val|test) | excluded_verified_copy_of_other_A_image_that_is_not_an_eligible_candidate | quarantined_label_conflict (verified match to another class)
  quarantined_uncertain_match | quarantined_embedding_outlier (z < -3.5 against the class centroid) | excluded_special_file (RGBA PNG) | eligible (family id assigned: eligible candidates that match each other form one family)
Writes ml/reports/realworld_v3/mendeley_candidates.csv and ml/mendeley/cache/cand_scores.npz.     python -m ml.realworld.v3.mendeley_candidates
"""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import PurePosixPath

import numpy as np
import torch

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.mendeley.analyze import MEND_TO_CANON, load
from ml.mendeley.hash_pass import CACHE, tasks_for
from ml.mendeley.verify import pair_score

K_SAME, K_OTHER = 24, 4
T_MATCH, T_UNC = 25, 13
REP = PROJECT_ROOT / "ml" / "reports" / "realworld_v3"


def main():
    classes, _ = load_class_mapping()
    A, MP = load("A"), load("mp_dataset")
    ma = np.load(CACHE / "match_arrays.npz", allow_pickle=True)
    fc = np.load(CACHE / "final_cat.npz", allow_pickle=True)
    catA = fc["catA"]
    eA, eM = np.load(CACHE / "emb_A.npy"), np.load(CACHE / "emb_mp_dataset.npy")
    tA, tMP = tasks_for("A"), tasks_for("mp_dataset")
    clsA = np.array([MEND_TO_CANON.get(PurePosixPath(str(m)).parts[1], PurePosixPath(str(m)).parts[1]) for m in A["member"]])
    root = str(MP["member"][0]).replace("\\", "/").split("/MP_dataset/")[0] + "/MP_dataset/"
    clsMP = np.array([str(x).replace("\\", "/").replace(root, "").split("/")[0] for x in MP["member"]])
    mp_split = ma["mp_split"]
    cand = np.where((catA == "no_match_found") & np.isin(clsA, classes) & A["ok"].astype(bool))[0]
    print("candidates", len(cand), flush=True)
    pool = np.concatenate([eA, eM]).astype(np.float16)
    pool_cls = np.concatenate([clsA, clsMP])
    nA = len(eA)
    Pt = torch.from_numpy(pool).cuda()
    ptask = tA + tMP                                                            # built ONCE (rebuilding it per pair is quadratic)
    pairs, owner = [], []
    for s in range(0, len(cand), 512):
        ids = cand[s:s + 512]
        sim = torch.from_numpy(eA[ids]).cuda() @ Pt.T
        sim[torch.arange(len(ids)), torch.from_numpy(ids).cuda()] = -2          # self
        same = torch.from_numpy(pool_cls[None, :] == clsA[ids][:, None]).cuda()
        sa = torch.where(same, sim, torch.full_like(sim, -2)).topk(K_SAME, dim=1).indices.cpu().numpy()
        so = torch.where(~same, sim, torch.full_like(sim, -2)).topk(K_OTHER, dim=1).indices.cpu().numpy()
        for r, q in enumerate(ids):
            for c in list(sa[r]) + list(so[r]):
                pairs.append((tA[q], ptask[int(c)]))
                owner.append((int(q), int(c)))
    print("pairs to verify", len(pairs), flush=True)
    with ProcessPoolExecutor(3) as ex:
        sc = np.array(list(ex.map(pair_score, pairs, chunksize=128)))
    best = {int(q): (-1, -1) for q in cand}
    best_cross = {int(q): (-1, -1) for q in cand}
    edges = []
    for (q, c), s in zip(owner, sc):
        if s > best[q][0]:
            best[q] = (int(s), c)
        if pool_cls[c] != clsA[q] and s > best_cross[q][0]:
            best_cross[q] = (int(s), c)
        if s >= T_MATCH and c < nA:
            edges.append((q, c))
    np.savez(CACHE / "cand_scores.npz", cand=cand, owner=np.array(owner), scores=sc)
    cand_set = set(int(x) for x in cand)
    # embedding outliers against the class centroid of ALL archive-A images of the class
    z = np.zeros(len(A["member"]))
    for c in classes:
        idx = np.where(clsA == c)[0]
        cen = eA[idx].astype(np.float32).mean(0)
        cen /= np.linalg.norm(cen)
        s = eA[idx].astype(np.float32) @ cen
        z[idx] = (s - s.mean()) / (s.std() + 1e-9)
    # first pass of decisions
    status, why = {}, {}
    for q in map(int, cand):
        b, c = best[q]
        mem = str(A["member"][q])
        if not mem.lower().endswith((".jpg", ".jpeg")):
            status[q], why[q] = "excluded", "special_file_not_jpeg"
        elif best_cross[q][0] >= T_MATCH:
            status[q], why[q] = "quarantined", f"label_conflict_verified_match_to_class_{pool_cls[best_cross[q][1]]}"
        elif b >= T_MATCH and c >= nA:
            status[q], why[q] = "excluded", f"verified_copy_of_MP_dataset_{mp_split[c - nA]}_split"
        elif b >= T_MATCH:
            status[q], why[q] = "pending_family", ""
        elif b >= T_UNC:
            status[q], why[q] = "quarantined", "uncertain_match_13_24_inliers"
        elif z[q] < -3.5:
            status[q], why[q] = "quarantined", "embedding_outlier_possible_label_problem"
        else:
            status[q], why[q] = "eligible", ""
    # families: candidates that match each other; a pending candidate whose verified partner is NOT an eligible-looking candidate inherits the exclusion
    parent = {q: q for q in map(int, cand)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for q, c in edges:
        if q in cand_set and c in cand_set:
            parent[find(q)] = find(c)
    for q in map(int, cand):
        if status[q] != "pending_family":
            continue
        partners = [c for qq, c in edges if qq == q]
        non_cand = [c for c in partners if c not in cand_set]
        if non_cand:
            status[q], why[q] = "excluded", "verified_copy_of_non_candidate_archive_A_image(" + str(catA[non_cand[0]]) + ")"
        else:
            status[q], why[q] = "eligible", ""
    # a family member that is excluded / quarantined pulls its whole family out (a copy of a quarantined photograph is not independent)
    fam = {}
    for q in map(int, cand):
        fam.setdefault(find(q), []).append(q)
    for r, members in fam.items():
        bad = [m for m in members if status[m] != "eligible"]
        if bad and len(members) > 1:
            for m in members:
                if status[m] == "eligible":
                    status[m], why[m] = "quarantined", "family_member_of_excluded_or_quarantined_image"
    REP.mkdir(parents=True, exist_ok=True)
    with open(REP / "mendeley_candidates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["member", "class", "status", "reason", "family_id", "family_size", "best_inliers", "best_cross_class_inliers", "z_centroid"])
        for q in map(int, cand):
            f = find(q)
            w.writerow([str(A["member"][q]), clsA[q], status[q], why[q], f, len(fam[f]), best[q][0], best_cross[q][0], round(float(z[q]), 2)])
    cnt = {}
    for q in map(int, cand):
        k = status[q] + ":" + (why[q].split("(")[0] if why[q] else "")
        cnt[k] = cnt.get(k, 0) + 1
    print(json.dumps(cnt, indent=1), flush=True)


if __name__ == "__main__":
    main()
