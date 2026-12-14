"""
build_partitions.py  (Stage E)
------------------------------
Builds the v3 partition file  ml/realworld/data_v3/partitions_v3.csv  (a NEW file: every historical and corrected file is left untouched).

Roles
  train / val_model / val_policy   fitting, early stopping, calibration + verification thresholds
  dev_test                         the corrected 2,263-image roster of the earlier work. It influenced development: it is a DEVELOPMENT set, never trained on, never called locked.
  locked_test                      sealed final-evaluation images, in three tiers that are always reported separately:
                                     S  source-separated  : a whole country / dataset (Portugal vineyards) that nothing was trained or tuned on
                                     V  vineyard-separated: whole GVLiD vineyards held out (same dataset and country as training vineyards: weaker than S)
                                     F  family-disjoint   : PlantCity families held out (SAME dataset: the weakest tier, optimistic for new sources)
  controlled_train                 validated Mendeley archive-A images (controlled background); capped when sampled; never used for any evaluation
  excluded_*                       exact duplicates, near duplicates of an evaluation image, label conflicts, non-plant photographs, family overflow

Rules (docs/REALWORLD_DATASET_V3.md section 2, docs/REALWORLD_LOCKED_TEST_SET.md): duplicate families (identical SHA-256, CLIP cosine >= FAM_T transitive) go to ONE role; at most 3 images
per family in training, 1 in validation / locked test; a candidate evaluation image with a near duplicate (cosine >= PAIR_T) in a TRAINING set of any collection (field train, PlantVillage,
Mendeley, other new-source training images) is excluded, and a training image with a near duplicate in an evaluation role is excluded.  Assignment is deterministic (seed in the script).

    python -m ml.realworld.v3.build_partitions
"""
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict

import numpy as np
import torch

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.mendeley.hash_pass import CACHE, tasks_for

V3 = PROJECT_ROOT / "ml" / "realworld" / "data_v3"
OUT_REP = PROJECT_ROOT / "ml" / "reports" / "realworld_v3"
SEED = "plantify-v3-2026-11-15"
FAM_T, PAIR_T, CROSS_T = 0.98, 0.95, 0.97   # family (transitive, same source / same vineyard), cross-collection protection, cross-role protection inside the new sources
PLANTCITY_FRAC = {"locked_test": 0.15, "val_model": 0.07, "val_policy": 0.08}   # family-disjoint, per class; remainder -> train
GVLID_LOCKED, GVLID_VALM, GVLID_VALP = 6, 3, 3                                      # vineyards (of 28)
PLANT_PROB_MIN = 0.20                                                               # CLIP plant probability below this -> flagged non-plant, not used
LIVE_FIELD = {"train": "train", "val_model": "val_model", "val_policy": "val_policy", "test": "dev_test"}
# (source, class) pairs whose SOURCE LABEL could not be verified and must not be ground truth until an expert reviews them.
# plantcity 'corn_gray_leaf_spot': the photographs (viewed 2026-11-15, docs/dataset_previews/acquisition/plantcity__corn_gray_leaf_spot.jpg) show whitish stippling / flecking,
# not the rectangular tan-grey lesions of gray leaf spot, and the same source lists 'holcus leaf spot' as a separate class; both the model probe (2 % recall) and the
# appearance disagree with the label. Held out for expert review: used in no training, validation or test role.
REVIEW_EXCLUDE = {("plantcity", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot")}


def h(*parts):
    return int(hashlib.sha256(("|".join(map(str, parts)) + SEED).encode()).hexdigest()[:12], 16)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def pairs_above(E, thr, chunk=1024):
    """All (i, j), i < j with cosine >= thr within E (float32, L2-normalised)."""
    E = torch.from_numpy(E)
    out = []
    for s in range(0, len(E), chunk):
        sim = E[s:s + chunk] @ E.T
        ii, jj = torch.nonzero(sim >= thr, as_tuple=True)
        for a, b in zip((ii + s).tolist(), jj.tolist()):
            if a < b:
                out.append((a, b))
    return out


def max_sim(Q, P, chunk=512):
    """For each row of Q the max cosine and argmax over rows of P."""
    Qt, Pt = torch.from_numpy(Q), torch.from_numpy(P)
    best, arg = [], []
    for s in range(0, len(Qt), chunk):
        v, a = (Qt[s:s + chunk] @ Pt.T).max(1)
        best.append(v), arg.append(a)
    return torch.cat(best).numpy(), torch.cat(arg).numpy()


def main():
    t0 = time.time()
    classes, _ = load_class_mapping()
    new = list(csv.DictReader(open(V3 / "new_sources_manifest.csv", encoding="utf-8")))
    field = list(csv.DictReader(open(V3 / "splits_corrected.csv", encoding="utf-8")))
    mend = list(csv.DictReader(open(V3 / "controlled_mendeley_manifest.csv", encoding="utf-8")))
    E_new = np.load(CACHE / "emb_new_sources.npy").astype(np.float32)
    plant_p = np.load(V3 / "new_sources_plant_prob.npy")
    assert len(E_new) == len(new) == len(plant_p)
    # ---- embeddings of the other collections (cached by the Mendeley audit) ----
    rw_manifest = list(csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data/manifest.csv", encoding="utf-8")))
    E_rw_all = np.load(CACHE / "emb_rw.npy").astype(np.float32)
    rw_idx = {r["path"]: i for i, r in enumerate(rw_manifest)}
    E_mp = np.load(CACHE / "emb_mp_dataset.npy").astype(np.float32)
    zipA = [t[2] for t in tasks_for("A")]
    E_A = np.load(CACHE / "emb_A.npy").astype(np.float32)
    zipA_idx = {m: i for i, m in enumerate(zipA)}
    print(f"loaded embeddings: new {E_new.shape} rw {E_rw_all.shape} mp {E_mp.shape} A {E_A.shape}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- families inside the new sources: identical SHA-256, or CLIP cosine >= FAM_T (same source), transitive ----
    uf = UF(len(new))
    first = {}
    for i, r in enumerate(new):
        k = (r["sha256_original"], r["vineyard"] if r["source"] == "gvlid" else "")   # GVLiD lists some identical files under several vineyards: never merge across vineyards
        if k in first:
            uf.union(first[k], i)
        else:
            first[k] = i
    n_sha_links = sum(1 for i in range(len(new)) if uf.find(i) != i)
    for a, b in pairs_above(E_new, FAM_T):
        if new[a]["source"] == new[b]["source"] and (new[a]["source"] != "gvlid" or new[a]["vineyard"] == new[b]["vineyard"]):
            uf.union(a, b)
    fam = [uf.find(i) for i in range(len(new))]
    fam_sizes = Counter(fam)
    print(f"families: {len(fam_sizes)} from {len(new)} images (sha links {n_sha_links}); largest {fam_sizes.most_common(3)}", flush=True)
    # label conflicts: the same family carrying more than one class label
    fam_labels = defaultdict(set)
    for i, f in enumerate(fam):
        fam_labels[f].add(new[i]["label"])
    conflict_fams = {f for f, ls in fam_labels.items() if len(ls) > 1}

    # ---- role of each new-source FAMILY ----
    role_of_family = {}
    gv_vineyards = sorted({r["vineyard"] for r in new if r["source"] == "gvlid"}, key=lambda v: h("vineyard", v))
    v_locked, v_valm, v_valp = (set(gv_vineyards[:GVLID_LOCKED]), set(gv_vineyards[GVLID_LOCKED:GVLID_LOCKED + GVLID_VALM]),
                                set(gv_vineyards[GVLID_LOCKED + GVLID_VALM:GVLID_LOCKED + GVLID_VALM + GVLID_VALP]))
    tier = {}
    pc_by_class = defaultdict(list)
    for i, r in enumerate(new):
        f = fam[i]
        if f in role_of_family:
            continue
        if r["source"] == "portugal":
            role_of_family[f], tier[f] = "locked_test", "S"
        elif r["source"] == "gvlid":
            v = r["vineyard"]
            role_of_family[f] = "locked_test" if v in v_locked else "val_model" if v in v_valm else "val_policy" if v in v_valp else "train"
            tier[f] = "V" if role_of_family[f] == "locked_test" else ""
        else:   # plantcity: stratified, family-disjoint, deterministic
            pc_by_class[r["label"]].append(f)
    for lab, fams in pc_by_class.items():
        fams = sorted(set(fams), key=lambda f: h("fam", f))
        n_img = {f: fam_sizes[f] for f in fams}
        total = sum(n_img.values())
        acc, cuts = 0, []
        for role in ("locked_test", "val_model", "val_policy"):
            cuts.append((role, PLANTCITY_FRAC[role] * total))
        bounds, c = [], 0.0
        for role, n in cuts:
            c += n
            bounds.append((role, c))
        for f in fams:
            role = next((rl for rl, b in bounds if acc < b), "train")
            role_of_family[f] = role
            tier[f] = "F" if role == "locked_test" else ""
            acc += n_img[f]

    # ---- per-image roles, one image per family in evaluation roles, <= 3 in training ----
    rows_out, notes = [], Counter()
    order = sorted(range(len(new)), key=lambda i: h("img", new[i]["image_id"]))
    kept_in_family = Counter()
    new_role = [None] * len(new)
    for i in order:
        r, f = new[i], fam[i]
        role = role_of_family[f]
        if (r["source"], r["label"]) in REVIEW_EXCLUDE:
            new_role[i] = "excluded_label_unverified_review"
        elif f in conflict_fams:
            new_role[i] = "excluded_label_conflict"
        elif plant_p[i] < PLANT_PROB_MIN:
            new_role[i] = "excluded_nonplant_review"
        else:
            cap = 3 if role == "train" else 1
            if kept_in_family[f] >= cap:
                new_role[i] = "excluded_family_overflow"
            else:
                kept_in_family[f] += 1
                new_role[i] = role
    # ---- near-duplicate protection against every other collection ----
    # (a) vs field images in live roles (evaluation roles of field: val_model / val_policy / dev_test; train)
    field_live = [(i, r) for i, r in enumerate(field) if r["corrected_split"] in LIVE_FIELD and r["domain"] == "field_or_web_unverified"]
    fl_emb = np.stack([E_rw_all[rw_idx[r["path"]]] for _, r in field_live])
    fl_role = [LIVE_FIELD[r["corrected_split"]] for _, r in field_live]
    sim_f, arg_f = max_sim(E_new, fl_emb)
    sim_mp, _ = max_sim(E_new, E_mp)
    mA = [i for i, r in enumerate(mend) if r["original_member"] in zipA_idx]
    sim_A, _ = max_sim(E_new, E_A[[zipA_idx[mend[i]["original_member"]] for i in mA]]) if mA else (np.zeros(len(new)), None)
    EVAL = {"val_model", "val_policy", "dev_test", "locked_test"}
    for i in range(len(new)):
        role = new_role[i]
        if role is None or role.startswith("excluded"):
            continue
        pr = fl_role[int(arg_f[i])]
        if sim_f[i] >= PAIR_T:
            if (role in EVAL) or (pr in EVAL):          # an eval image near an eval image or a train image, or a train image near an eval image
                new_role[i] = "excluded_near_duplicate_of_field"
                continue
        if sim_mp[i] >= PAIR_T and role in EVAL:
            new_role[i] = "excluded_near_duplicate_of_plantvillage"
            continue
        if sim_A[i] >= PAIR_T and role in EVAL:
            new_role[i] = "excluded_near_duplicate_of_mendeley"
    # (a2) exact byte-identical images that ended up in different roles (e.g. the same file under two GVLiD vineyards): the higher-priority role keeps it, every other copy is dropped
    PRIO = {"locked_test": 3, "val_policy": 2, "val_model": 1, "train": 0}
    by_sha = defaultdict(list)
    for i, r in enumerate(new):
        if new_role[i] in PRIO:
            by_sha[r["sha256_original"]].append(i)
    n_exact_cross = 0
    for idxs in by_sha.values():
        if len({new_role[i] for i in idxs}) > 1:
            keep = max(idxs, key=lambda i: (PRIO[new_role[i]], -i))
            for i in idxs:
                if new_role[i] != new_role[keep]:
                    new_role[i] = "excluded_exact_duplicate_across_roles"
                    n_exact_cross += 1
    print(f"exact duplicates across roles dropped: {n_exact_cross}", flush=True)
    # (b) inside the new sources, CLIP is style-dominated (hundreds of neighbours >= 0.95 within one source), so near-duplicates are NOT transitively merged below FAM_T.
    #     Instead the EVALUATION image of any cross-role pair with cosine >= CROSS_T is dropped; training images are never dropped for this reason.
    PRIORITY = {"locked_test": 3, "val_policy": 2, "val_model": 1, "train": 0}
    for a, b in pairs_above(E_new, CROSS_T):
        ra, rb = new_role[a], new_role[b]
        if ra is None or rb is None or ra.startswith("excluded") or rb.startswith("excluded") or ra == rb:
            continue
        if ra == "train":
            victim = b                                   # evaluation image of a train/eval pair
        elif rb == "train":
            victim = a
        else:                                            # two different evaluation roles: keep the higher-priority one (locked > val_policy > val_model)
            victim = a if PRIORITY[ra] < PRIORITY[rb] else b
        new_role[victim] = "excluded_near_duplicate_across_roles"

    for i, r in enumerate(new):
        rows_out.append({"path": r["path"], "label": r["label"], "role": new_role[i], "domain": r["domain"], "source": r["source"], "group": f"{r['source']}:{fam[i]}",
                         "sha256": r["sha256_original"], "tier": tier.get(fam[i], "") if new_role[i] == "locked_test" else "", "vineyard": r["vineyard"],
                         "note": f"clip_max_vs_field={sim_f[i]:.3f}"})

    # ---- existing field rows ----
    for r in field:
        role = LIVE_FIELD.get(r["corrected_split"]) if r["domain"] == "field_or_web_unverified" else None
        role = role or ("excluded_" + (r["domain"] if r["domain"] != "field_or_web_unverified" else r["corrected_split"]))
        rows_out.append({"path": r["path"], "label": r["label"], "role": role, "domain": r["domain"], "source": r["dataset"], "group": f"{r['dataset']}:{r['group_id']}",
                         "sha256": "", "tier": "", "vineyard": "", "note": ""})
    # ---- Mendeley controlled (train only; never an evaluation image) ----
    A_sim_eval, _ = max_sim(E_A[[zipA_idx[mend[i]["original_member"]] for i in mA]],
                            np.concatenate([E_new[[i for i, rl in enumerate(new_role) if rl in EVAL]], fl_emb[[k for k, rl in enumerate(fl_role) if rl in EVAL]]])) if mA else (np.zeros(0), None)
    near_eval = {mA[k] for k in range(len(mA)) if A_sim_eval[k] >= PAIR_T}
    for i, r in enumerate(mend):
        role = "controlled_train" if i not in near_eval else "excluded_near_duplicate_of_eval"
        rows_out.append({"path": r["path"], "label": r["label"], "role": role, "domain": r["domain"], "source": "mendeleyA", "group": r["family_id"], "sha256": r["sha256"],
                         "tier": "", "vineyard": "", "note": ""})

    out = V3 / "partitions_v3.csv"
    cols = ["path", "label", "role", "domain", "source", "group", "sha256", "tier", "vineyard", "note"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_out)

    # ---- summary ----
    by = defaultdict(Counter)
    for r in rows_out:
        by[r["role"]][r["source"]] += 1
    summary = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": SEED, "family_threshold": FAM_T, "pair_threshold": PAIR_T, "n_rows": len(rows_out),
               "families_new_sources": len(fam_sizes), "exact_sha_links": n_sha_links, "label_conflict_families": len(conflict_fams),
               "gvlid_vineyards": {"locked_test": sorted(v_locked), "val_model": sorted(v_valm), "val_policy": sorted(v_valp)},
               "role_by_source": {k: dict(v) for k, v in sorted(by.items())},
               "locked_by_tier_class": {f"{t}|{lab}": n for (t, lab), n in sorted(Counter((r["tier"], r["label"]) for r in rows_out if r["role"] == "locked_test").items())}}
    OUT_REP.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(OUT_REP / "partitions_v3_summary.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "locked_by_tier_class"}, indent=1)[:3000])
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
