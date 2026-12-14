"""
evaluate_field.py
-----------------
INDEPENDENT external evaluation of the image-aware analysis pipeline on real-world photographs. Applies the policy tuned on DEVELOPMENT data
(backend/analysis_config.json; ml/field/tune_policy.py) to TEST data only:

  plantdoc_test, plantwild, plantpathology2021, digigreen   (separate datasets/sources; images that are CLIP near-duplicates (cos >= 0.95) of any reference or
                                                             development image are EXCLUDED, role "excluded_duplicate", and counted in the report)
  pv_test                                                   the held-out PlantVillage test split (in-distribution lab photographs)
  unrelated (test half)                                     flowers, animals, human faces, buildings, ground textures, unfamiliar leaves (false-acceptance test)

Reported (per dataset and pooled over the field datasets), for the PRIMARY model's prediction on supported images unless stated:
  overall accuracy (ALL images, regardless of verification status), macro precision / recall / F1, per-class precision / recall / F1 / support, confusion matrix,
  crop-level accuracy, accuracy of every model and of the three-model average,
  status distribution CONFIRMED / UNCERTAIN / REJECTED (+ rejection states), accuracy of the CONFIRMED subset and its coverage (selective accuracy),
  false rejection rate (supported image REJECTED), non-confirmation rate (UNCERTAIN + REJECTED), false acceptance rate (unsupported image CONFIRMED),
  visual-retrieval quality (top-1 neighbour label accuracy, precision@5).
Overall accuracy and selective accuracy are different quantities and are never mixed.

    python -m ml.field.evaluate_field   -> ml/reports/field/external_eval.json (+ confusion matrices)
"""

import csv
import json
from datetime import datetime

import numpy as np
from scipy.special import softmax
from sklearn.metrics import precision_recall_fscore_support

from ml.common.labels import crop_of
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.field import analysis_core as AC
from ml.field.extract_field_features import FEATURES, OWN_MODELS
from ml.field.tune_policy import SPACES, load, roles, select

OUT = PROJECT_ROOT / "ml" / "reports" / "field"
FIELD_TESTS = ["plantdoc_test", "plantwild", "plantpathology2021", "digigreen"]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(max(0, c - h)), 4), round(float(min(1, c + h)), 4)]


def rate(k, n):
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "ci95": wilson(int(k), int(n))}


def main():
    cfg = json.load(open(PROJECT_ROOT / "backend/analysis_config.json", encoding="utf-8"))
    vcfg = json.load(open(PROJECT_ROOT / "backend/validation_artifacts/validation_config.json", encoding="utf-8"))
    classes = json.load(open(PROJECT_ROOT / "ml/data/class_mapping.json", encoding="utf-8"))["classes"]
    crops = sorted({crop_of(c) for c in classes})
    cls_crop = np.array([crops.index(crop_of(c)) for c in classes])
    R = roles()
    T, primary, view, embed = cfg["temperatures"], cfg["primary_model"], cfg["view"], SPACES[cfg["embedding_space"]]
    q, dark = vcfg["quality"], vcfg.get("quality_dark", {}).get("min_brightness")
    pth, lth = vcfg["clip"]["thresholds"]["plant_prob"], vcfg["clip"]["thresholds"]["leaf_prob"]

    pdt = load("plantdoc_train")
    role = np.array([R.get(str(p), "") for p in pdt["paths"]])
    ref_pd, pvr = select(pdt, (role == "reference") & (pdt["labels"] >= 0)), load("pv_ref")
    ref_emb = np.concatenate([embed(ref_pd), embed(pvr)])
    ref_lab = np.concatenate([ref_pd["labels"], pvr["labels"]]).astype(int)
    lab_emb = embed(pvr)

    def analyse(d):
        """Applies the full pipeline to a feature bundle; returns per-image arrays."""
        n = len(d["paths"])
        pm = {m: softmax(d[f"{m}_{view}_logits"] / T[m], axis=1) for m in OWN_MODELS}
        cand = pm[primary].argmax(1)
        top1 = np.stack([pm[m].argmax(1) for m in OWN_MODELS])
        n_agree, _ = AC.agreement(top1, cand)
        votes, sims, nn = AC.knn_votes(embed(d), ref_emb, ref_lab, len(classes), cfg["knn_k"])
        _, lsims, _ = AC.knn_votes(embed(d), lab_emb, np.zeros(len(lab_emb), int), 1, 5)
        _, dsims, _ = AC.knn_votes(embed(d), ref_emb, ref_lab, len(classes), cfg["domain"]["top_n"])
        dom, lab_sim = dsims.mean(1), lsims.mean(1)
        plant, leaf = d["clip_probs"][:, :12].sum(1), d["clip_probs"][:, :5].sum(1)
        state, status = [], []
        for i in range(n):
            qs, sh, br = d["quality"][i]
            qf = [name for name, bad in (("low_resolution", qs < q["min_side"]), ("blurry", sh < q["min_sharpness"]), ("too_dark", dark is not None and br < dark)) if bad]
            st_, sx_, _ = AC.decide_state(quality_failures=qf, plant_prob=plant[i], leaf_prob=leaf[i], domain_score=dom[i], lab_sim=lab_sim[i], n_agree=n_agree[i],
                                          visual_share=votes[i, cand[i]], calibrated_conf=pm[primary][i, cand[i]], predicted_healthy=classes[cand[i]].endswith("___healthy"),
                                          cfg=cfg, plant_threshold=pth, leaf_threshold=lth)
            status.append(st_)
            state.append(sx_)
        state, status = np.array(state), np.array(status)
        return {"cand": cand, "state": state, "status": status, "pm": pm, "votes": votes, "nn": nn, "sims": sims, "n_agree": n_agree}

    def summarize(name, d, supported_only_metrics=True):
        a = analyse(d)
        y, sup = d["labels"], d["supported"].astype(bool) if "supported" in d else (d["labels"] >= 0)
        lab = (y >= 0) & sup
        out = {"n_images": int(len(y)), "n_supported_labelled": int(lab.sum()), "n_unsupported": int((~sup).sum())}
        st = a["status"]
        out["status_distribution_all_images"] = {s: rate((st == s).sum(), len(st)) for s in (AC.CONFIRMED, AC.UNCERTAIN, AC.REJECTED)}
        out["state_counts_all_images"] = {s: int((a["state"] == s).sum()) for s in sorted(set(a["state"]))}
        if lab.any():
            yl, cand = y[lab], a["cand"][lab]
            out["accuracy_overall_primary_model"] = rate((cand == yl).sum(), len(yl))
            out["accuracy_by_model"] = {m: rate((a["pm"][m][lab].argmax(1) == yl).sum(), len(yl)) for m in OWN_MODELS}
            out["accuracy_three_model_average"] = rate((np.mean([a["pm"][m] for m in OWN_MODELS], axis=0)[lab].argmax(1) == yl).sum(), len(yl))
            out["crop_level_accuracy_primary_model"] = rate((cls_crop[cand] == cls_crop[yl]).sum(), len(yl))
            present = sorted(set(yl.tolist()) | set(cand.tolist()))
            p, r, f, s = precision_recall_fscore_support(yl, cand, labels=sorted(set(yl.tolist())), average=None, zero_division=0)
            lbls = sorted(set(yl.tolist()))
            out["macro_precision_recall_f1_over_classes_present"] = {"precision": float(p.mean()), "recall": float(r.mean()), "f1": float(f.mean()), "n_classes": len(lbls)}
            out["per_class"] = {classes[l]: {"precision": float(pp), "recall": float(rr), "f1": float(ff), "support": int(ss)} for l, pp, rr, ff, ss in zip(lbls, p, r, f, s)}
            cm = np.zeros((len(classes), len(classes)), int)
            for t_, p_ in zip(yl, cand):
                cm[t_, p_] += 1
            out["confusion_matrix"] = cm.tolist()
            sl = st[lab]
            conf = sl == AC.CONFIRMED
            out["confirmed_subset"] = {"coverage": rate(conf.sum(), len(sl)), "accuracy_of_confirmed": rate((cand[conf] == yl[conf]).sum(), int(conf.sum())),
                                       "accuracy_of_not_confirmed": rate((cand[~conf] == yl[~conf]).sum(), int((~conf).sum()))}
            out["false_rejection_rate_supported_images"] = rate((sl == AC.REJECTED).sum(), len(sl))
            out["not_confirmed_rate_supported_images"] = rate((sl != AC.CONFIRMED).sum(), len(sl))
            # visual retrieval quality (RAG retrieval evaluation): neighbour labels vs the true class
            nn = a["nn"][lab]
            out["visual_retrieval"] = {"top1_neighbour_label_accuracy": rate((ref_lab[nn[:, 0]] == yl).sum(), len(yl)),
                                       "vote_label_accuracy": rate((a["votes"][lab].argmax(1) == yl).sum(), len(yl)),
                                       "precision_at_5": float(np.mean([(ref_lab[nn[i, :5]] == yl[i]).mean() for i in range(len(yl))])),
                                       "crop_precision_at_5": float(np.mean([(cls_crop[ref_lab[nn[i, :5]]] == cls_crop[yl[i]]).mean() for i in range(len(yl))])),
                                       "visual_vote_agrees_with_model": rate((a["votes"][lab].argmax(1) == cand).sum(), len(yl))}
            # "provisional agreement": the field-tier rule found best on development data (it is NOT enabled for confirmation because its dev precision target was not
            # reached); measured here on test data so the interface can quote a real figure for UNCERTAIN results in which all evidence channels agree
            rule = cfg["verify_field"]
            passes = (a["state"][lab] == "UNCERTAIN_PREDICTION")
            prov = passes & (a["n_agree"][lab] >= rule["min_agree"]) & (a["votes"][lab][np.arange(lab.sum()), cand] >= rule["min_visual_share"])                 & (a["pm"][primary][lab][np.arange(lab.sum()), cand] >= rule["min_confidence"])
            out["provisional_agreement"] = {"rule": {k: rule[k] for k in ("min_agree", "min_visual_share", "min_confidence")}, "coverage_of_supported_images": rate(prov.sum(), len(yl)),
                                            "precision": rate((cand[prov] == yl[prov]).sum(), int(prov.sum()))}
            out["disagreement"] = {"all_three_models_agree": rate((a["n_agree"][lab] == 3).sum(), len(yl)),
                                   "accuracy_when_all_agree": rate((cand[a["n_agree"][lab] == 3] == yl[a["n_agree"][lab] == 3]).sum(), int((a["n_agree"][lab] == 3).sum()))}
        if (~sup).any():
            su = st[~sup]
            out["false_acceptance_rate_unsupported_images"] = rate((su == AC.CONFIRMED).sum(), len(su))
            out["unsupported_status_distribution"] = {s: rate((su == s).sum(), len(su)) for s in (AC.CONFIRMED, AC.UNCERTAIN, AC.REJECTED)}
            out["unsupported_by_category"] = {c: {"n": int((d["source_category"][~sup] == c).sum()), "confirmed": int(((d["source_category"][~sup] == c) & (su == AC.CONFIRMED)).sum())}
                                              for c in sorted(set(d["source_category"][~sup].tolist()))[:60]} if "source_category" in d else {}
        return out, a, lab

    rep = {"created": datetime.now().isoformat(timespec="seconds"), "policy": {k: cfg[k] for k in ("view", "primary_model", "knn_k", "embedding_space", "domain", "lab_like", "verify_lab", "verify_field")},
           "n_reference_images": int(len(ref_lab)), "datasets": {}}
    pooled_y, pooled_c, pooled_lab_status, pooled_prov = [], [], [], []
    for s in FIELD_TESTS:
        d = load(s)
        d["labels"] = d["labels"].copy()
        keep = np.array([R.get(str(p), "") == "test" for p in d["paths"]])
        rep["datasets"][s] = {"excluded_as_near_duplicates": int((~keep).sum())}
        res, a, lab = summarize(s, select(d, keep))
        rep["datasets"][s].update(res)
        sel = select(d, keep)
        pooled_y.append(sel["labels"][lab]); pooled_c.append(a["cand"][lab]); pooled_lab_status.append(a["status"][lab])
        rule = cfg["verify_field"]
        nl = int(lab.sum())
        pooled_prov.append((a["state"][lab] == "UNCERTAIN_PREDICTION") & (a["n_agree"][lab] >= rule["min_agree"]) & (a["votes"][lab][np.arange(nl), a["cand"][lab]] >= rule["min_visual_share"])
                           & (a["pm"][primary][lab][np.arange(nl), a["cand"][lab]] >= rule["min_confidence"]))
    # pooled over field datasets (supported images only)
    y, c, st = np.concatenate(pooled_y), np.concatenate(pooled_c), np.concatenate(pooled_lab_status)
    lbls = sorted(set(y.tolist()))
    p, r, f, sp = precision_recall_fscore_support(y, c, labels=lbls, average=None, zero_division=0)
    cm = np.zeros((len(classes), len(classes)), int)
    for t_, p_ in zip(y, c):
        cm[t_, p_] += 1
    macro_by_dataset = [rep["datasets"][s]["accuracy_overall_primary_model"]["rate"] for s in FIELD_TESTS if "accuracy_overall_primary_model" in rep["datasets"][s]]
    rep["pooled_field_test"] = {"n_supported_labelled": int(len(y)), "accuracy_overall_primary_model": rate((c == y).sum(), len(y)),
                                "mean_of_per_dataset_accuracies": float(np.mean(macro_by_dataset)),
                                "macro_precision_recall_f1": {"precision": float(p.mean()), "recall": float(r.mean()), "f1": float(f.mean()), "n_classes": len(lbls)},
                                "per_class": {classes[l]: {"precision": float(pp), "recall": float(rr), "f1": float(ff), "support": int(ss)} for l, pp, rr, ff, ss in zip(lbls, p, r, f, sp)},
                                "confusion_matrix": cm.tolist(), "confirmed_coverage": rate((st == AC.CONFIRMED).sum(), len(st)),
                                "accuracy_of_confirmed": rate((c[st == AC.CONFIRMED] == y[st == AC.CONFIRMED]).sum(), int((st == AC.CONFIRMED).sum())),
                                "false_rejection_rate": rate((st == AC.REJECTED).sum(), len(st)), "not_confirmed_rate": rate((st != AC.CONFIRMED).sum(), len(st)),
                                "target_95_percent_reached": bool((c == y).mean() >= 0.95),
                                "provisional_agreement": {"coverage": rate(np.concatenate(pooled_prov).sum(), len(y)), "precision": rate((c[np.concatenate(pooled_prov)] == y[np.concatenate(pooled_prov)]).sum(), int(np.concatenate(pooled_prov).sum()))}}
    # in-distribution lab photographs and unrelated images
    pv = load("pv_test") if (FEATURES / "pv_test.npz").is_file() else None
    if pv is not None:
        rep["pv_test"] = summarize("pv_test", pv)[0]
    unr = load("unrelated")
    ut = select(unr, unr["half"] == "test")
    ut["labels"] = np.full(len(ut["paths"]), -1)
    ut["supported"] = np.zeros(len(ut["paths"]), int)
    rep["unrelated_test_half"] = summarize("unrelated", ut)[0]
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(OUT / "external_eval.json", "w", encoding="utf-8"), indent=2)
    P = rep["pooled_field_test"]
    print("pooled field test n", P["n_supported_labelled"], "acc", P["accuracy_overall_primary_model"]["rate"], "macro F1", round(P["macro_precision_recall_f1"]["f1"], 3),
          "| confirmed coverage", P["confirmed_coverage"]["rate"], "| not confirmed", P["not_confirmed_rate"]["rate"], "| target 95% reached:", P["target_95_percent_reached"])
    for s in FIELD_TESTS:
        r_ = rep["datasets"][s]
        print(f"  {s:20s} n_sup {r_.get('n_supported_labelled')} acc {r_.get('accuracy_overall_primary_model', {}).get('rate')} crop-acc {r_.get('crop_level_accuracy_primary_model', {}).get('rate')} "
              f"confirmed {r_['status_distribution_all_images'][AC.CONFIRMED]['rate']} FAR {r_.get('false_acceptance_rate_unsupported_images', {}).get('rate')} excl {r_['excluded_as_near_duplicates']}")
    if "pv_test" in rep:
        r_ = rep["pv_test"]
        print("  pv_test acc", r_["accuracy_overall_primary_model"]["rate"], "confirmed", r_["status_distribution_all_images"][AC.CONFIRMED]["rate"], "FRR", r_["false_rejection_rate_supported_images"]["rate"],
              "acc confirmed", r_["confirmed_subset"]["accuracy_of_confirmed"]["rate"])
    u = rep["unrelated_test_half"]
    print("  unrelated test FAR", u["false_acceptance_rate_unsupported_images"])


if __name__ == "__main__":
    main()
