"""
rw_vs_controlled.py  (Stage A)
------------------------------
REVERSE check of the project's own real-world data: is any supported "real-world" image of ml/realworld/data/manifest.csv a copy of a PlantVillage-style (controlled) image of MP_dataset or of
Mendeley archive A?  Same funnel as the Mendeley audit: top-K CLIP candidates among A and MP_dataset, ORB / RANSAC verification (inliers >= 25 verified, 13..24 uncertain), the query also mirrored.
Writes ml/reports/realworld_v3/rw_vs_controlled_matches.csv (one row per supported real-world image; nothing is modified).
    python -m ml.realworld.v3.rw_vs_controlled
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import PurePosixPath

import numpy as np

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.mendeley.hash_pass import CACHE, tasks_for
from ml.mendeley.verify import pair_score, topk

K = 12
OUT = PROJECT_ROOT / "ml" / "reports" / "realworld_v3" / "rw_vs_controlled_matches.csv"


def main():
    rw = list(csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data/manifest.csv", encoding="utf-8")))
    idx = [i for i, r in enumerate(rw) if r["supported"] == "1" and r["label"]]
    tRW, tA, tMP = tasks_for("rw"), tasks_for("A"), tasks_for("mp_dataset")
    eR, eA, eM = (np.load(CACHE / f"emb_{n}.npy") for n in ("rw", "A", "mp_dataset"))
    pool = np.concatenate([eA, eM])
    ptask = tA + tMP
    ci, cs = topk(eR[idx], pool, k=K)
    pairs, own = [], []
    for r, i in enumerate(idx):
        for c in ci[r][:K]:
            pairs.append((tRW[i], ptask[c]))
            own.append((r, int(c)))
    print("pairs", len(pairs), flush=True)
    with ProcessPoolExecutor(3) as ex:
        sc = list(ex.map(pair_score, pairs, chunksize=64))
    best = np.full(len(idx), -1)
    bestc = np.full(len(idx), -1)
    for (r, c), s in zip(own, sc):
        if s > best[r]:
            best[r], bestc[r] = s, c
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "dataset", "label", "best_inliers", "matched_pool", "matched_member"])
        for r, i in enumerate(idx):
            c = int(bestc[r])
            w.writerow([rw[i]["path"], rw[i]["dataset"], rw[i]["label"], int(best[r]), "A" if c < len(tA) else "MP", ptask[c][2] if c >= 0 else ""])
    print("done", len(idx), "images; verified (>=25):", int((best >= 25).sum()), "uncertain:", int(((best >= 13) & (best < 25)).sum()), flush=True)


if __name__ == "__main__":
    main()
