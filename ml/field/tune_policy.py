"""
tune_policy.py
--------------
Chooses the image-aware verification policy from DEVELOPMENT data only, by explicit rules (nothing is read from a test set):

  development images   PlantDoc-train photographs with role "dev" (field photographs of supported crops, labelled), PlantDoc-train "dev" images of
                       unsupported categories, a 3,000-image PlantVillage validation sample, and the DEV half of the unrelated-image collection.
  reference images     the visual reference index (role "reference": PlantVillage reference subset + the other half of PlantDoc-train, group-disjoint from dev).

Choices (each printed with the numbers that justified it; all written to ml/reports/field/policy_tuning.json and backend/analysis_config.json):
  1. VIEW      full image vs leaf crop vs crop on neutral background: the one with the highest dev accuracy of the primary model (kept only if it beats `full`
               by >= 2 percentage points, otherwise `full`: simpler is preferred).
  2. CANDIDATE primary model (ViT / MobileNetV2 / CNN / three-model average): highest dev accuracy on the field images.
  3. SPACE+k   embedding space of the visual reference index (CLIP image embedding / ViT penultimate embedding / their concatenation) and number of
               neighbours k in {5, 10, 20}: the pair with the highest dev accuracy of the neighbour vote.
  4. DOMAIN    gate on the mean cosine similarity of the 5 nearest references: highest ID retention in {99, 98, 95, 90 %} (ID = dev field + PlantVillage validation
               sample) such that the pooled false-acceptance on dev unrelated + dev unsupported images is <= 5 %.
  5. VERIFY    TWO tiers, because lab-style and field photographs behave very differently. An image is "lab-like" when its mean cosine similarity to the 5
               nearest PlantVillage (lab) reference photographs is >= the 5th percentile of the same quantity over the PlantVillage validation sample.
               Each tier has thresholds (min models agreeing, min visual share, min calibrated confidence), chosen by grid search:
                 lab tier    largest PlantVillage-validation coverage among combinations with precision >= 99 %;
                 field tier  largest coverage on dev FIELD images among combinations with precision >= 95 % and n >= 20 confirmed; if none reaches 95 %, the
                             combination with the highest Wilson lower bound of precision among those with n >= 30 (and `target_reached` is false).
               Both tiers also require a confirmed-rate <= 1 % on the dev unrelated / unsupported images.

    python -m ml.field.tune_policy
"""

import csv
import itertools
import json
from datetime import datetime

import numpy as np
from scipy.special import softmax

from ml.common.labels import crop_of
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.field import analysis_core as AC
from ml.field.extract_field_features import FEATURES, OWN_MODELS

CONFIG = PROJECT_ROOT / "backend" / "analysis_config.json"
REPORT = PROJECT_ROOT / "ml" / "reports" / "field" / "policy_tuning.json"
def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


SPACES = {   # visual-retrieval embedding spaces compared on development data
    "clip": lambda d: d["clip_emb"],
    "vit": lambda d: unit(d["vit_full_feat"]),
    "clip+vit": lambda d: unit(np.concatenate([d["clip_emb"], unit(d["vit_full_feat"])], 1)),
}
PRECISION_TARGET = 0.95
MAX_OOD_CONFIRMED = 0.01
RETENTIONS = (0.99, 0.98, 0.95, 0.90)


def load(name):
    d = np.load(FEATURES / f"{name}.npz")
    return {k: d[k] for k in d.files}


def roles():
    return {r["path"]: r["role"] for r in csv.DictReader(open(PROJECT_ROOT / "ml/field/roles.csv", encoding="utf-8"))}


def select(d, mask):
    n = len(d["paths"])
    return {k: (v[mask] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in d.items()}


def main():
    classes = json.load(open(PROJECT_ROOT / "ml/data/class_mapping.json", encoding="utf-8"))["classes"]
    crops = sorted({crop_of(c) for c in classes})
    cls_crop = np.array([crops.index(crop_of(c)) for c in classes])
    vcfg = json.load(open(PROJECT_ROOT / "backend/validation_artifacts/validation_config.json", encoding="utf-8"))
    T = {m: vcfg["models"][m]["temperature"] for m in OWN_MODELS}
    R = roles()

    pdt = load("plantdoc_train")
    role = np.array([R.get(str(p), "") for p in pdt["paths"]])
    ref_pd = select(pdt, (role == "reference") & (pdt["labels"] >= 0))
    dev = select(pdt, (role == "dev") & (pdt["labels"] >= 0))
    dev_unsup = select(pdt, (role == "dev") & (pdt["labels"] < 0))
    pvr, pvv, unr = load("pv_ref"), load("pv_val"), load("unrelated")
    unr_dev = select(unr, unr["half"] == "dev")
    ref_lab = np.concatenate([ref_pd["labels"], pvr["labels"]]).astype(int)
    rep = {"created": datetime.now().isoformat(timespec="seconds"), "n_reference": int(len(ref_lab)), "n_reference_field": int(len(ref_pd["labels"])),
           "n_reference_lab": int(len(pvr["labels"])), "n_dev_field": int(len(dev["labels"])), "n_dev_field_unsupported": int(len(dev_unsup["paths"])),
           "n_dev_pv_val": int(len(pvv["labels"])), "n_dev_unrelated": int(len(unr_dev["paths"]))}
    print(rep)

    def probs(d, m, view):
        return softmax(d[f"{m}_{view}_logits"] / T[m], axis=1)
    acc = lambda p, d: float((p.argmax(1) == d["labels"]).mean())  # noqa: E731

    # 1. view
    views = {v: {m: acc(probs(dev, m, v), dev) for m in OWN_MODELS} for v in ("full", "crop", "masked")}
    rep["view_dev_accuracy"] = views
    best_view = max(views, key=lambda v: views[v]["vit"])
    view = best_view if views[best_view]["vit"] - views["full"]["vit"] >= 0.02 else "full"
    print("views", views, "->", view)
    # 2. candidate
    cand_acc = {m: acc(probs(dev, m, view), dev) for m in OWN_MODELS}
    cand_acc["average_of_three"] = acc(np.mean([probs(dev, m, view) for m in OWN_MODELS], axis=0), dev)
    primary = max(cand_acc, key=cand_acc.get)
    primary = "vit" if primary == "average_of_three" and cand_acc["average_of_three"] - cand_acc["vit"] < 0.02 else primary
    rep["candidate_dev_accuracy"], rep["primary_model"] = cand_acc, primary
    print("candidate accuracies", cand_acc, "->", primary if primary != "average_of_three" else "vit")
    if primary == "average_of_three":
        primary = "vit"     # the candidate must be ONE model's prediction so that model, label and score stay auditable
    # 3. embedding space + k
    knn = {}
    for sp, f in SPACES.items():
        ref_e = np.concatenate([f(ref_pd), f(pvr)])
        for kk in (5, 10, 20):
            v, _, _ = AC.knn_votes(f(dev), ref_e, ref_lab, len(classes), kk)
            knn[f"{sp}|k={kk}"] = float((v.argmax(1) == dev["labels"]).mean())
    best_key = max(knn, key=knn.get)
    space, k = best_key.split("|k=")[0], int(best_key.split("|k=")[1])
    rep["knn_dev_accuracy"], rep["space"], rep["k"] = knn, space, k
    print("kNN dev accuracy", {a_: round(b_, 3) for a_, b_ in knn.items()}, "-> space", space, "k", k)
    embed = SPACES[space]
    ref_emb = np.concatenate([embed(ref_pd), embed(pvr)])

    def features(d):
        pm = {m: probs(d, m, view) for m in OWN_MODELS}
        cand = pm[primary].argmax(1)
        top1 = np.stack([pm[m].argmax(1) for m in OWN_MODELS])
        n_agree, _ = AC.agreement(top1, cand)
        votes, sims, _ = AC.knn_votes(embed(d), ref_emb, ref_lab, len(classes), k)
        return {"cand": cand, "n_agree": n_agree, "conf": pm[primary].max(1), "vshare": votes[np.arange(len(cand)), cand],
                "dom": sims[:, :5].mean(1), "plant": d["clip_probs"][:, :12].sum(1)}
    F = {"dev": features(dev), "unsup": features(dev_unsup), "pv": features(pvv), "unr": features(unr_dev)}
    # 4. domain gate (field-aware: similarity to the reference photographs, field + lab)
    from ml.ood import scores as S
    id_dom = np.concatenate([F["dev"]["dom"], F["pv"]["dom"]])
    ood_dom = np.concatenate([F["unsup"]["dom"], F["unr"]["dom"]])
    chosen = None
    for r in RETENTIONS:
        th = S.threshold_for_retention(id_dom, r)
        far = float((ood_dom >= th).mean())
        if far <= 0.05:
            chosen = (r, th, far)
            break
    if chosen is None:
        r = RETENTIONS[-1]
        th = S.threshold_for_retention(id_dom, r)
        chosen = (r, th, float((ood_dom >= th).mean()))
    rep["domain"] = {"retention": chosen[0], "threshold": chosen[1], "dev_ood_far": chosen[2], "meets_target": chosen[2] <= 0.05,
                     "auroc_dev_field_vs_ood": S.auroc(F["dev"]["dom"], ood_dom)}
    print("domain gate", rep["domain"])
    # 5. two-tier verification thresholds
    dom_th = chosen[1]
    lab_emb = embed(pvr)

    def lab_sim(d):
        _, sims, _ = AC.knn_votes(embed(d), lab_emb, np.zeros(len(lab_emb), int), 1, 5)
        return sims.mean(1)
    for key, d in (("dev", dev), ("unsup", dev_unsup), ("pv", pvv), ("unr", unr_dev)):
        F[key]["lab_sim"] = lab_sim(d)
    tau_lab = float(np.percentile(F["pv"]["lab_sim"], 5))
    rep["lab_like_threshold"] = {"rule": "5th percentile of mean top-5 cosine to PlantVillage references over the PlantVillage validation sample", "threshold": tau_lab,
                                 "dev_field_lab_like_fraction": float((F["dev"]["lab_sim"] >= tau_lab).mean()), "unrelated_lab_like_fraction": float((F["unr"]["lab_sim"] >= tau_lab).mean())}
    print("lab-like threshold", rep["lab_like_threshold"])

    def wilson_lb(k_, n_, z=1.96):
        if n_ == 0:
            return 0.0
        p_ = k_ / n_
        den = 1 + z * z / n_
        return (p_ + z * z / (2 * n_) - z * np.sqrt(p_ * (1 - p_) / n_ + z * z / (4 * n_ * n_))) / den

    def ok_mask(f, rule, lab):
        m_ = (f["dom"] >= dom_th) & (f["n_agree"] >= rule[0]) & (f["vshare"] >= rule[1]) & (f["conf"] >= rule[2])
        return m_ & ((f["lab_sim"] >= tau_lab) if lab else (f["lab_sim"] < tau_lab))
    combos = list(itertools.product((1, 2, 3), (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), (0.0, 0.5, 0.7, 0.9, 0.95, 0.99)))
    ood_conf = lambda rule, lab: float(np.concatenate([ok_mask(F["unsup"], rule, lab), ok_mask(F["unr"], rule, lab)]).mean())  # noqa: E731
    # lab tier: PlantVillage validation sample
    lab_rows = []
    for rule in combos:
        mk = ok_mask(F["pv"], rule, True)
        n = int(mk.sum())
        if n:
            lab_rows.append({"rule": rule, "coverage": n / len(mk), "precision": float((F["pv"]["cand"][mk] == pvv["labels"][mk]).mean()), "ood": ood_conf(rule, True)})
    lab_ok = [g for g in lab_rows if g["precision"] >= 0.99 and g["ood"] <= MAX_OOD_CONFIRMED]
    if lab_ok:   # among rules within 1 percentage point of the best coverage, take the STRICTEST (most verification) -- extra checks that cost almost nothing are kept
        top = max(g["coverage"] for g in lab_ok)
        lab_best = max((g for g in lab_ok if g["coverage"] >= top - 0.01), key=lambda g: g["rule"])
    else:
        lab_best = max(lab_rows, key=lambda g: g["precision"])
    # field tier: dev field images that are not lab-like
    field_rows = []
    for rule in combos:
        mk = ok_mask(F["dev"], rule, False)
        n = int(mk.sum())
        if n:
            kk = int((F["dev"]["cand"][mk] == dev["labels"][mk]).sum())
            field_rows.append({"rule": rule, "n": n, "coverage": n / len(mk), "precision": kk / n, "wilson_lb": float(wilson_lb(kk, n)), "ood": ood_conf(rule, False)})
    f_ok = [g for g in field_rows if g["precision"] >= PRECISION_TARGET and g["n"] >= 20 and g["ood"] <= MAX_OOD_CONFIRMED]
    if f_ok:
        field_best, reached = max(f_ok, key=lambda g: g["coverage"]), True
    else:
        pool = [g for g in field_rows if g["n"] >= 30 and g["ood"] <= MAX_OOD_CONFIRMED] or [g for g in field_rows if g["n"] >= 30]
        field_best, reached = max(pool, key=lambda g: g["wilson_lb"]), False
    rep["verification"] = {"lab_tier": lab_best, "field_tier": field_best, "target_precision_field": PRECISION_TARGET, "field_target_reached": reached}
    rep["field_tier_frontier"] = sorted(field_rows, key=lambda g: -g["wilson_lb"])[:12]
    print("lab tier", lab_best)
    print("field tier", field_best, "target reached:", reached)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(REPORT, "w", encoding="utf-8"), indent=2)
    cfg = {"created": rep["created"], "derived_by": "ml/field/tune_policy.py (development data only)", "view": view, "primary_model": primary, "knn_k": k,
           "embedding_space": space, "domain": {"top_n": 5, "threshold": dom_th, "retention": chosen[0]}, "lab_like": {"top_n": 5, "threshold": tau_lab},
           "verify_lab": {"min_agree": lab_best["rule"][0], "min_visual_share": lab_best["rule"][1], "min_confidence": lab_best["rule"][2]},
           "verify_field": {"min_agree": field_best["rule"][0], "min_visual_share": field_best["rule"][1], "min_confidence": field_best["rule"][2], "target_reached": reached,
                            "enabled": reached,   # a tier may CONFIRM only if its precision target was reached on development data
                            "dev_precision_of_best_rule": field_best["precision"], "dev_confirmed_n": field_best["n"], "dev_wilson_lb": field_best["wilson_lb"]},
           "temperatures": T}
    json.dump(cfg, open(CONFIG, "w", encoding="utf-8"), indent=2)
    print("wrote", CONFIG.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
