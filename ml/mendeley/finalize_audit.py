"""
finalize_audit.py -- Stages 3-4: turns the measured hash / embedding / ORB-verification results into the final classification of every Mendeley image and the 36-class accounting.
Thresholds (chosen from the calibration controls, see ml/reports/mendeley/{verify,calibration_best8}.json):
   verified match  ORB inliers >= 25   (best-of-8 cross-class chance level: 99.5th percentile 17.5, so 25 is above chance; 99.8 % of positive controls reach it)
   uncertain       13..24
   no match found  <= 12
Categories, in this priority (one per image):
   corrupt | exact duplicate of an MP_dataset file | identical to another file earlier in the SAME archive | (B only) byte-identical to an archive-A file |
   verified match (augmented / near copy) of an MP_dataset image, a real-world image, or another archive image | uncertain | no match found (candidate new photograph)
Writes ml/reports/mendeley/audit_final.json.      python -m ml.mendeley.finalize_audit
"""
import collections
import csv
import json
from pathlib import PurePosixPath

import numpy as np

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.mendeley.analyze import EXTRA, MEND_TO_CANON, load

CACHE = PROJECT_ROOT / "ml" / "mendeley" / "cache"
OUT = PROJECT_ROOT / "ml" / "reports" / "mendeley" / "audit_final.json"
T_MATCH, T_UNC = 25, 13
CLASSES, _ = load_class_mapping()


def canon(member):
    c = PurePosixPath(str(member)).parts[1]
    return MEND_TO_CANON.get(c, c)


def main():
    A, B, MP, RW = load("A"), load("B"), load("mp_dataset"), load("rw")
    ma = np.load(CACHE / "match_arrays.npz", allow_pickle=True)
    va = np.load(CACHE / "verify_arrays.npz", allow_pickle=True)
    bonly = ma["B_only_idx"]
    nA, nBo, nMP = len(A["member"]), len(bonly), len(MP["member"])
    off = {"A": 0, "Bonly": nA, "MP": nA + nBo, "RW": nA + nBo + nMP}
    pool_src, pool_cls = va["pool_src"], va["pool_cls"]
    mp_split, rw_role = ma["mp_split"], ma["rw_role"]
    queries, best, bestc = va["queries"], va["best_inliers"], va["best_cand"]
    qpos = {int(q): i for i, q in enumerate(queries)}
    mp_sha = set(MP["sha256"].tolist())
    cls_A = np.array([canon(m) for m in A["member"]])
    cls_B = np.array([canon(m) for m in B["member"]])
    # ---- archive A
    def classify(arch, d, cls, pool_offset_fn):
        n = len(d["member"])
        cat = np.empty(n, dtype=object)
        detail = np.empty(n, dtype=object)
        seen = {}
        for i in range(n):
            if not d["ok"][i]:
                cat[i], detail[i] = "corrupt", ""
                continue
            s = d["sha256"][i]
            if s in mp_sha:
                cat[i], detail[i] = "exact_duplicate_of_MP_dataset", ""
            elif s in seen:
                cat[i], detail[i] = "identical_to_earlier_file_in_same_archive", ""
            else:
                cat[i], detail[i] = "?", ""
            seen.setdefault(s, i)
        return cat, detail

    catA, detA = classify("A", A, cls_A, None)
    catB, detB = classify("B", B, cls_B, None)
    # B: byte-identical to an A file
    shaA = set(A["sha256"].tolist())
    for i in range(len(B["member"])):
        if catB[i] == "?" and B["sha256"][i] in shaA:
            catB[i] = "identical_to_archive_A_file"
        elif catB[i] == "identical_to_earlier_file_in_same_archive" and B["sha256"][i] in shaA:
            catB[i] = "identical_to_archive_A_file"
    found = collections.defaultdict(list)

    def resolve(i_global, arch_cls_i):
        """description of the best verified candidate"""
        qi = qpos[i_global]
        b, c = int(best[qi]), int(bestc[qi])
        return b, c

    def assign(cat, det, cls, global_index):
        for i in range(len(cat)):
            if cat[i] != "?":
                continue
            g = global_index(i)
            if g not in qpos:
                cat[i], det[i] = "no_match_found", "not queried"
                continue
            b, c = resolve(g, i)
            if b >= T_MATCH:
                src = pool_src[c]
                if src == "MP":
                    where = "MP_dataset image (%s split)" % mp_split[c - off["MP"]]
                elif src == "RW":
                    where = "real-world image (role %s)" % rw_role[c - off["RW"]]
                else:
                    where = "archive A photograph" if src == "A" else "other B-only file"
                same = (pool_cls[c] == cls[i]) if pool_cls[c] != "" else None
                cat[i] = "verified_match:" + src
                det[i] = {"inliers": b, "matched": where, "same_class": same, "matched_class": str(pool_cls[c])}
            elif b >= T_UNC:
                cat[i], det[i] = "uncertain_match", {"inliers": b}
            else:
                cat[i], det[i] = "no_match_found", {"inliers": b}

    assign(catA, detA, cls_A, lambda i: i)
    bo_pos = {int(x): k for k, x in enumerate(bonly)}
    # for B: B-only files map to pool index nA + k
    assign(catB, detB, cls_B, lambda i: (nA + bo_pos[i]) if i in bo_pos else -1)
    rep = {"thresholds": {"verified_match_inliers": T_MATCH, "uncertain_inliers": T_UNC}, "archives": {}, "per_class": {}}
    for key, cat, det, cls in (("A", catA, detA, cls_A), ("B", catB, detB, cls_B)):
        cnt = collections.Counter(c.split(":")[0] if c.startswith("verified") else c for c in cat)
        fine = collections.Counter(cat)
        rep["archives"][key] = {"images": int(len(cat)), "categories": dict(cnt), "verified_match_by_pool_source": {k.split(":")[1]: v for k, v in fine.items() if k.startswith("verified")}}
        # where do verified / exact matches into MP_dataset land (partition leakage risk)?
        d = A if key == "A" else B
        rep["archives"][key]["verified_matches_to_MP_by_MP_split"] = dict(collections.Counter(str(x["matched"]) for x in det if isinstance(x, dict) and "matched" in x and "MP_dataset" in x["matched"]))
        rep["archives"][key]["verified_matches_to_real_world_by_role"] = dict(collections.Counter(str(x["matched"]) for x in det if isinstance(x, dict) and "matched" in x and "real-world" in x["matched"]))
        cross = [(i, x) for i, x in enumerate(det) if isinstance(x, dict) and x.get("same_class") is False]
        rep["archives"][key]["verified_matches_to_a_DIFFERENT_class(label conflict or shared photograph)"] = len(cross)
        rep["archives"][key]["cross_class_examples"] = [{"member": str(d["member"][i]), "own_class": cls[i], "matched_class": x["matched_class"], "inliers": x["inliers"]} for i, x in cross[:40]]
    # exact MP match splits by sha lookup
    mp_idx = {}
    for i, s in enumerate(MP["sha256"]):
        if s:
            mp_idx.setdefault(s, i)
    for key, cat, d in (("A", catA, A), ("B", catB, B)):
        rep["archives"][key]["exact_matches_to_MP_by_MP_split"] = dict(collections.Counter(str(mp_split[mp_idx[d["sha256"][i]]]) for i in range(len(cat)) if cat[i] == "exact_duplicate_of_MP_dataset"))
    # ---- per class (36 + 3 extras)
    train_counts = collections.Counter(np.array([p for p in ma["mp_cls"]])[mp_split == "train"].tolist())
    rw_splits = {r["path"]: r for r in csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data/splits.csv", encoding="utf-8"))}
    rw_train = collections.Counter(r["label"] for r in rw_splits.values() if r["split"] == "train")
    mp_total = collections.Counter(np.array([p for p in ma["mp_cls"]]).tolist())

    def tally(cat, cls, c):
        m = cls == c
        cc = collections.Counter(cat[m])
        return {"images": int(m.sum()), "corrupt": cc.get("corrupt", 0), "exact_duplicate_of_MP_dataset": cc.get("exact_duplicate_of_MP_dataset", 0),
                "identical_to_earlier_file_in_same_archive": cc.get("identical_to_earlier_file_in_same_archive", 0), "identical_to_archive_A_file": cc.get("identical_to_archive_A_file", 0),
                "verified_match_augmented_or_near_copy": sum(v for k, v in cc.items() if k.startswith("verified")), "uncertain": cc.get("uncertain_match", 0),
                "no_match_found_candidate_new": cc.get("no_match_found", 0)}

    for c in CLASSES + EXTRA:
        a, b = tally(catA, cls_A, c), tally(catB, cls_B, c)
        rep["per_class"][c] = {"existing_MP_dataset_images": int(mp_total.get(c, 0)), "existing_MP_dataset_train": int(train_counts.get(c, 0)), "existing_real_world_train": int(rw_train.get(c, 0)), "A": a, "B": b,
                               "additional_usable_candidates_A(no_match_found)": a["no_match_found_candidate_new"], "additional_usable_candidates_B_only(no_match_found)": b["no_match_found_candidate_new"]}
    # B-only accounting
    bo = collections.Counter()
    for k in range(len(bonly)):
        cc = catB[bonly[k]]
        bo[cc.split(":")[0] if cc.startswith("verified") else cc] += 1
        if cc.startswith("verified"):
            bo["verified->" + cc.split(":")[1]] += 1
    rep["B_only_files"] = {"count": int(len(bonly)), "categories": dict(bo)}
    OUT.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    np.savez(CACHE / "final_cat.npz", catA=catA.astype(str), catB=catB.astype(str))
    for k in ("A", "B"):
        print(k, json.dumps(rep["archives"][k]["categories"]), "| exact->MP split", rep["archives"][k]["exact_matches_to_MP_by_MP_split"])
        print("   verified by source", rep["archives"][k]["verified_match_by_pool_source"], "| MP splits", rep["archives"][k]["verified_matches_to_MP_by_MP_split"], "| cross-class", rep["archives"][k]["verified_matches_to_a_DIFFERENT_class(label conflict or shared photograph)"])
    print("B-only", rep["B_only_files"])


if __name__ == "__main__":
    main()
