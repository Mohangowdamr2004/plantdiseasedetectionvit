"""
assign_roles.py
---------------
Assigns every external image a ROLE so that development, reference and test data never overlap:

  reference   photographs that may be put into the visual reference index (retrieved as evidence)   : PlantVillage reference subset (train split) +
              half of the PlantDoc TRAIN images
  dev         photographs used to tune pipeline choices and verification thresholds                  : the other half of the PlantDoc TRAIN images
  test        independent test data, never used for any choice                                       : PlantDoc test, PlantWild, Plant Pathology 2021, DigiGreen
              (separate datasets with separate sources) + the held-out PlantVillage test split + the unrelated-image TEST half
  excluded    a test image whose CLIP embedding is a near-duplicate (cosine >= DUP) of ANY reference / dev image: it is removed from the test data
              (web-scraped datasets overlap), and counted in the report.

PlantDoc-train images are split into reference / dev by NEAR-DUPLICATE GROUPS (connected components at cosine >= DUP), so a photograph and its
duplicates always fall on the same side. Plant "source" is not recorded by these datasets, so groups are the available proxy.

    python -m ml.field.assign_roles       -> ml/field/roles.csv, ml/reports/field/roles_report.json
"""

import csv
import hashlib
import json

import numpy as np

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.field.extract_field_features import FEATURES

DUP = 0.95
TEST_SETS = ["plantdoc_test", "plantwild", "plantpathology2021", "digigreen"]


def components(sim, thr):
    n = len(sim)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    ii, jj = np.where(np.triu(sim >= thr, 1))
    for a, b in zip(ii, jj):
        parent[find(a)] = find(b)
    return np.array([find(i) for i in range(n)])


def main():
    roles = {}   # path -> (set, role)
    rep = {"duplicate_threshold_cosine": DUP}
    train = np.load(FEATURES / "plantdoc_train.npz")
    paths, emb = [str(p) for p in train["paths"]], train["clip_emb"]
    grp = components(emb @ emb.T, DUP)
    rep["plantdoc_train"] = {"images": len(paths), "near_duplicate_groups": int(len(set(grp))), "images_in_multi_image_groups": int(sum(1 for g in set(grp) if (grp == g).sum() > 1) and (np.bincount(np.unique(grp, return_inverse=True)[1]) > 1).sum())}
    ref_idx, dev_idx = [], []
    for i, g in enumerate(grp):
        side = int(hashlib.sha1(f"{g}".encode()).hexdigest(), 16) % 2     # deterministic group assignment
        (ref_idx if side == 0 else dev_idx).append(i)
        roles[paths[i]] = ("plantdoc_train", "reference" if side == 0 else "dev")
    rep["plantdoc_train"].update({"reference": len(ref_idx), "dev": len(dev_idx)})
    pv = np.load(FEATURES / "pv_ref.npz") if (FEATURES / "pv_ref.npz").is_file() else None
    ref_emb = [emb[ref_idx], emb[dev_idx]]
    if pv is not None:
        for p in pv["paths"]:
            roles[str(p)] = ("pv_ref", "reference")
        ref_emb.append(pv["clip_emb"])
    guard = np.concatenate(ref_emb)           # everything a test image must NOT duplicate
    rep["test"] = {}
    for s in TEST_SETS:
        f = FEATURES / f"{s}.npz"
        if not f.is_file():
            continue
        d = np.load(f)
        mx = (d["clip_emb"] @ guard.T).max(1)
        dup = mx >= DUP
        for p, x in zip(d["paths"], dup):
            roles[str(p)] = (s, "excluded_duplicate" if x else "test")
        rep["test"][s] = {"images": int(len(dup)), "excluded_as_near_duplicates_of_reference_or_dev": int(dup.sum()), "kept_for_test": int((~dup).sum())}
    out = PROJECT_ROOT / "ml" / "field" / "roles.csv"
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "set", "role"])
        for p, (s, r) in sorted(roles.items()):
            w.writerow([p, s, r])
    (PROJECT_ROOT / "ml" / "reports" / "field").mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(PROJECT_ROOT / "ml" / "reports" / "field" / "roles_report.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
