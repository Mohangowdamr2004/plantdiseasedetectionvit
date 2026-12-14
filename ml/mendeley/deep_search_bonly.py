"""deep_search_bonly.py -- for the B-only files that the standard search (K=8 over the whole pool) did not match (no_match_found or uncertain), a deeper class-restricted search:
the 30 most CLIP-similar images of the SAME class among archive A and MP_dataset, each verified with the same ORB / RANSAC test (threshold 25). Result: how many of the unmatched
B-only files are nevertheless transformed copies of a known photograph.   python -m ml.mendeley.deep_search_bonly"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import PurePosixPath

import numpy as np
import torch

from ml.mendeley.analyze import MEND_TO_CANON, load
from ml.mendeley.verify import CACHE, OUT, pair_score, tasks_for

K2, T = 30, 25


def main():
    A, B, MP = load("A"), load("B"), load("mp_dataset")
    m = np.load(CACHE / "match_arrays.npz", allow_pickle=True)
    fc = np.load(CACHE / "final_cat.npz", allow_pickle=True)
    bonly = m["B_only_idx"]
    catB = fc["catB"]
    sel = [k for k, i in enumerate(bonly) if catB[i] in ("no_match_found", "uncertain_match")]
    eA, eBo, eMP = (np.load(CACHE / f"emb_{n}.npy") for n in ("A", "Bonly", "mp_dataset"))
    tA, tB, tMP = tasks_for("A"), tasks_for("B"), tasks_for("mp_dataset")
    cls_of = lambda mem: MEND_TO_CANON.get(PurePosixPath(str(mem)).parts[1], PurePosixPath(str(mem)).parts[1])  # noqa: E731
    clsA = np.array([cls_of(x) for x in A["member"]])
    clsBo = np.array([cls_of(B["member"][i]) for i in bonly])
    root = str(MP["member"][0]).replace("\\", "/").split("/MP_dataset/")[0] + "/MP_dataset/"
    clsMP = np.array([str(x).replace("\\", "/").replace(root, "").split("/")[0] for x in MP["member"]])
    pairs, owner = [], []
    for k in sel:
        c = clsBo[k]
        pa, pm = np.where(clsA == c)[0], np.where(clsMP == c)[0]
        P = np.concatenate([eA[pa], eMP[pm]]).astype(np.float32)
        s = torch.from_numpy(P).cuda().half() @ torch.from_numpy(eBo[k].astype(np.float32)).cuda().half()
        top = s.topk(K2).indices.cpu().numpy()
        for t in top:
            task = tA[pa[t]] if t < len(pa) else tMP[pm[t - len(pa)]]
            pairs.append((tB[bonly[k]], task))
            owner.append(k)
    with ProcessPoolExecutor(3) as ex:
        sc = np.array(list(ex.map(pair_score, pairs, chunksize=64)))
    best = {}
    for k, v in zip(owner, sc):
        best[k] = max(best.get(k, -1), v)
    arr = np.array([best[k] for k in sel])
    out = {"searched_B_only_files": len(sel), "candidates_per_file": K2, "verified_copy(>=25)": int((arr >= T).sum()), "uncertain(13-24)": int(((arr >= 13) & (arr < T)).sum()), "still_no_match(<=12)": int((arr < 13).sum()),
           "still_no_match_by_class": {c: int(sum(1 for k in sel if clsBo[k] == c and best[k] < 13)) for c in sorted(set(clsBo[sel]))}}
    np.savez(CACHE / "deep_bonly.npz", sel=np.array(sel), best=arr)
    print(json.dumps(out))
    (OUT.parent / "deep_search_bonly.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
