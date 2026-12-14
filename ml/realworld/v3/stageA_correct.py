"""
stageA_correct.py  (Stage A)
----------------------------
Applies the approved correction of the project's real-world data to NEW, versioned files; the historical ml/realworld/data/{manifest,splits}.csv are NOT modified.

Input    ml/reports/realworld_v3/rw_vs_controlled_matches.csv   (every supported real-world image vs PlantVillage-style images: top-12 CLIP candidates + ORB / RANSAC)
Rule     inliers >= 25  -> verified PlantVillage-style copy: the image is CONTROLLED-domain data, not field evidence ("controlled_copy")
         inliers 18-24  -> uncertain provenance: quarantined from every field role until reviewed
         otherwise      -> unchanged
Action   a verified copy is removed from every real-world role (train / val_model / val_policy / test).  It is NOT added to controlled training data: it duplicates an image the controlled data
         already contains (MP_dataset) or that Stage B evaluates (archive A), and a copy of a PlantVillage val / test image must never be trained on.
Output   ml/realworld/data_v3/splits_corrected.csv   (all rows of the historical splits, with historical_split, corrected_split, domain, correction_reason, match details)
         ml/realworld/data_v3/corrections.csv        (only the rows that changed)
         ml/reports/realworld_v3/stageA_summary.json
    python -m ml.realworld.v3.stageA_correct
"""
import csv
import collections
import json
from pathlib import Path, PurePosixPath

import numpy as np

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.mendeley.hash_pass import CACHE

REP = PROJECT_ROOT / "ml" / "reports" / "realworld_v3"
DATA3 = PROJECT_ROOT / "ml" / "realworld" / "data_v3"
T_MATCH, T_UNC = 25, 18   # 13-17 is the calibrated chance level (99.5th percentile of best-of-8 cross-class scores = 17.5): flagged, not removed


def main():
    classes, c2i = load_class_mapping()
    DATA3.mkdir(parents=True, exist_ok=True)
    hist = list(csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data/splits.csv", encoding="utf-8")))
    man = {r["path"]: r for r in csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data/manifest.csv", encoding="utf-8"))}
    match = {r["path"]: r for r in csv.DictReader(open(REP / "rw_vs_controlled_matches.csv", encoding="utf-8"))}
    # MP split of a matched image
    mp_man = {r["path"]: r["split"] for r in csv.DictReader(open(PROJECT_ROOT / "ml/data/manifest.csv", encoding="utf-8"))}
    root = str(PROJECT_ROOT / "MP_dataset").replace("\\", "/") + "/"
    MP = np.load(CACHE / "mp_dataset.npz")
    A = np.load(CACHE / "A.npz")
    sha_to_mp = {}
    for m_, s in zip(MP["member"], MP["sha256"]):
        sha_to_mp.setdefault(s, str(m_).replace("\\", "/").replace(root, ""))
    a_sha = {str(m_): s for m_, s in zip(A["member"], A["sha256"])}

    def matched_info(r):
        if r["matched_pool"] == "MP":
            rel = r["matched_member"].replace("\\", "/").replace(root, "")
            return rel.split("/")[0], mp_man.get(rel, "not_in_manifest"), "MP_dataset"
        mem = r["matched_member"]
        cls = PurePosixPath(mem).parts[1] if "/" in mem else ""
        rel = sha_to_mp.get(a_sha.get(mem, ""))
        return cls, (mp_man.get(rel, "n/a") if rel else "not_in_MP_dataset"), "Mendeley_A"

    rows, changed = [], []
    for h in hist:
        r = match.get(h["path"])
        domain, reason, why = "field_or_web_unverified", "", {}
        corrected = h["split"]
        if r is not None:
            inl = int(r["best_inliers"])
            if inl >= T_MATCH:
                mcls, msplit, src = matched_info(r)
                domain, corrected = "controlled_copy", ("removed_from_field_roles" if h["split"] != "excluded" else "excluded")
                reason = "verified_PlantVillage_style_copy"
                why = {"inliers": inl, "matched_source": src, "matched_class_folder": mcls, "matched_MP_split": msplit}
            elif inl >= T_UNC:
                domain, corrected = "uncertain_provenance", ("quarantined" if h["split"] != "excluded" else "excluded")
                reason = "uncertain_match_18_24_inliers"
                why = {"inliers": inl}
        row = {"path": h["path"], "dataset": h["dataset"], "label": h["label"], "historical_split": h["split"], "corrected_split": corrected, "domain": domain, "correction_reason": reason,
               "inliers": why.get("inliers", ""), "matched_source": why.get("matched_source", ""), "matched_class_folder": why.get("matched_class_folder", ""), "matched_MP_split": why.get("matched_MP_split", ""),
               "group_id": h["group_id"], "origin_split": h["origin_split"], "license": h["license"]}
        rows.append(row)
        if corrected != h["split"]:
            changed.append(row)
    fields = list(rows[0])
    for name, lst in (("splits_corrected.csv", rows), ("corrections.csv", changed)):
        with open(DATA3 / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(lst)
    # ---- statistics
    by_ds = collections.defaultdict(collections.Counter)
    for r in changed:
        by_ds[r["dataset"]][(r["historical_split"], r["domain"])] += 1
    test_changed = [r for r in changed if r["historical_split"] == "test"]
    summ = {"rows_total": len(rows), "rows_changed": len(changed),
            "changed_by_dataset_and_historical_role": {d: {f"{a}|{b}": n for (a, b), n in c.items()} for d, c in by_ds.items()},
            "changed_by_domain": dict(collections.Counter(r["domain"] for r in changed)),
            "extended_total": sum(1 for r in rows if r["dataset"] == "plantdoc_extended"),
            "extended_changed": sum(1 for r in changed if r["dataset"] == "plantdoc_extended"),
            "extended_by_historical_role": dict(collections.Counter(r["historical_split"] for r in rows if r["dataset"] == "plantdoc_extended")),
            "extended_verified_copies_by_historical_role": dict(collections.Counter(r["historical_split"] for r in changed if r["dataset"] == "plantdoc_extended" and r["domain"] == "controlled_copy")),
            "test_images_removed": len(test_changed), "test_images_removed_by_dataset": dict(collections.Counter(r["dataset"] for r in test_changed)),
            "test_images_removed_by_class": dict(collections.Counter(r["label"] for r in test_changed)),
            "test_removed_matched_MP_split": dict(collections.Counter(r["matched_MP_split"] for r in test_changed)),
            "matched_label_agreement(extended)": dict(collections.Counter(("same_class" if (r["matched_class_folder"] == r["label"]) else "different_class_folder") for r in changed if r["dataset"] == "plantdoc_extended" and r["domain"] == "controlled_copy")),
            "corrected_split_totals": dict(collections.Counter(r["corrected_split"] for r in rows)), "historical_split_totals": dict(collections.Counter(r["historical_split"] for r in rows))}
    # per-class field images per corrected role
    per = {s: collections.Counter(r["label"] for r in rows if r["corrected_split"] == s) for s in ("train", "val_model", "val_policy", "test")}
    summ["per_class_corrected"] = {c: {s: per[s].get(c, 0) for s in per} for c in classes}
    hist_per = {s: collections.Counter(r["label"] for r in rows if r["historical_split"] == s) for s in ("train", "val_model", "val_policy", "test")}
    summ["per_class_historical"] = {c: {s: hist_per[s].get(c, 0) for s in hist_per} for c in classes}
    (REP / "stageA_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if not k.startswith("per_class")}, indent=1))


if __name__ == "__main__":
    main()
