"""calibrate_best8.py -- negative control that matches the real query procedure: for 1,500 labelled images, the BEST ORB-inlier score over their 8 most CLIP-similar candidates of a DIFFERENT class
(none can be the same photograph, except the genuine cross-class duplicates that the audit reports separately). Gives the chance level of a best-of-8 score."""
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor

from ml.mendeley.verify import (CACHE, K, OUT, PROJECT_ROOT, PurePosixPath, csv, load, MEND_TO_CANON, pair_score, tasks_for, topk)


def main():
    A, B, MP, RW = load("A"), load("B"), load("mp_dataset"), load("rw")
    m = np.load(CACHE / "match_arrays.npz")
    bonly = m["B_only_idx"]
    tA, tB, tMP, tRW = tasks_for("A"), tasks_for("B"), tasks_for("mp_dataset"), tasks_for("rw")
    pool_task = tA + [tB[i] for i in bonly] + tMP + tRW
    pool_emb = np.concatenate([np.load(CACHE / f"emb_{n}.npy") for n in ("A", "Bonly", "mp_dataset", "rw")])
    pv = np.load(CACHE / "verify_arrays.npz", allow_pickle=True)
    pool_cls = pv["pool_cls"]
    pool_sha = np.concatenate([A["sha256"], B["sha256"][bonly], MP["sha256"], RW["sha256"]])
    rng = np.random.default_rng(1)
    lab = np.where(pool_cls != "")[0]
    samp = rng.choice(lab, 1500, replace=False)
    ci, _ = topk(pool_emb[samp], pool_emb, exclude_self_offset=samp, k=60)
    pairs, owner = [], []
    for r, q in enumerate(samp):
        n = 0
        for c in ci[r]:
            if pool_cls[c] != "" and pool_cls[c] != pool_cls[q] and pool_sha[c] != pool_sha[q]:
                pairs.append((pool_task[q], pool_task[c]))
                owner.append(r)
                n += 1
                if n == K:
                    break
    with ProcessPoolExecutor(3) as ex:
        sc = np.array(list(ex.map(pair_score, pairs, chunksize=32)))
    best = np.full(len(samp), -1)
    for r, v in zip(owner, sc):
        best[r] = max(best[r], v)
    out = {"queries": int(len(samp)), "pairs": int(len(sc)), "best_of_8_cross_class_percentiles(50,90,95,99,99.5)": np.percentile(best, [50, 90, 95, 99, 99.5]).tolist(),
           "counts_at_or_above": {str(t): int((best >= t).sum()) for t in (10, 12, 15, 20, 25, 30, 40, 60, 100)}, "sorted_top": np.sort(best)[-20:].tolist()}
    print(json.dumps(out))
    (CACHE.parent.parent / "reports" / "mendeley" / "calibration_best8.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
