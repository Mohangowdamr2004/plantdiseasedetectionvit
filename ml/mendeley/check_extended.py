"""check_extended.py -- are the 200 `plantdoc_extended` images (used earlier as real-world training/test data for Tomato spider mites / target spot) copies of PlantVillage-style photographs?
Same funnel as verify.py: top-8 CLIP candidates among archive A and MP_dataset, ORB/RANSAC inliers >= 25 = verified copy."""
import csv, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.mendeley.hash_pass import CACHE, tasks_for
from ml.mendeley.verify import pair_score, topk

def main():
    rw = list(csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data/manifest.csv", encoding="utf-8")))
    idx = [i for i, r in enumerate(rw) if r["dataset"] == "plantdoc_extended"]
    tRW, tA, tMP = tasks_for("rw"), tasks_for("A"), tasks_for("mp_dataset")
    eR, eA, eM = (np.load(CACHE / f"emb_{n}.npy") for n in ("rw", "A", "mp_dataset"))
    P = np.concatenate([eA, eM]); tasks = tA + tMP
    ci, _ = topk(eR[idx], P, k=8)
    pairs, own = [], []
    for r, i in enumerate(idx):
        for c in ci[r][:8]:
            pairs.append((tRW[i], tasks[c])); own.append(r)
    with ProcessPoolExecutor(3) as ex:
        sc = list(ex.map(pair_score, pairs, chunksize=16))
    best = np.full(len(idx), -1)
    for r, s in zip(own, sc): best[r] = max(best[r], s)
    splits = {r["path"]: r for r in csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data/splits.csv", encoding="utf-8"))}
    roles = [splits.get(rw[i]["path"], {}).get("split", "n/a") for i in idx]
    out = {"images": len(idx), "verified_copy_of_a_PlantVillage_style_image(>=25)": int((best >= 25).sum()), "uncertain(13-24)": int(((best >= 13) & (best < 25)).sum()), "no_match(<=12)": int((best < 13).sum()),
           "verified_by_role_in_ml/realworld_splits": {r: int(sum(1 for b, rr in zip(best, roles) if b >= 25 and rr == r)) for r in sorted(set(roles))}}
    print(json.dumps(out)); (PROJECT_ROOT / "ml/reports/mendeley/plantdoc_extended_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
