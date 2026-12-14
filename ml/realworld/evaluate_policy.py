"""
evaluate_policy.py  (Phase 5 + Phase 7, items 7-10)
---------------------------------------------------
Builds and evaluates the confirmation policy of ml/realworld/policy.py from CACHED features:

  1. temperatures (per model) and the ensemble decoding are chosen on rw_val_policy
  2. reference index = PlantVillage reference photographs + real-world TRAIN photographs; the visual evidence of every query comes from its k nearest references
  3. validation gates (quality, plant presence, domain similarity): thresholds from development data only (rw_val_policy supported images, unsup_dev, unrel_dev)
  4. stacker (logistic regression) fitted on rw_val_policy (+ unsup_dev / unrel_dev as negatives); confirmation threshold chosen on 5-fold OUT-OF-FOLD scores:
     the largest coverage whose precision is >= --target (default 0.97, i.e. a 2-point safety margin above the 95 % requirement) with >= --min-confirmed images
  5. the SAME fixed policy is applied once to rw_test / unsup_test / unrel_test / pv_test and reported with Wilson intervals

    python -m ml.realworld.evaluate_policy --models vit_rw_v2 mobilenetv2_rw_v2 cnn_rw_v2 --space clip+vit_rw_v2 --tag rw_v2
"""
import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld import metrics as M
from ml.realworld import policy as P
from ml.realworld.evaluate_models import CLASSES, CLS_CROP, REPORTS, feats, meta, view_logits
from ml.realworld.retrieval import embed

VCFG = json.load(open(PROJECT_ROOT / "backend/validation_artifacts/validation_config.json", encoding="utf-8"))
Q_MIN_SIDE, Q_SHARP, Q_DARK = VCFG["quality"]["min_side"], VCFG["quality"]["min_sharpness"], VCFG["quality_dark"]["min_brightness"]
EVAL_SETS = ["rw_val_policy", "rw_test", "unsup_dev", "unsup_test", "unrel_dev", "unrel_test", "pv_val", "pv_test"]


def build_bundle(set_name, mids, space, Rem, Rlab, temps, view, mode, weights):
    mt = meta(set_name)
    logits = [view_logits(feats(set_name, m), view) for m in mids]
    Pm, ens = P.ensemble(logits, temps, weights)
    cand = P.decode(ens, CLS_CROP, mode)
    q = embed(set_name, space)
    kl, ks = P.knn_arrays(q, Rem, Rlab, 10)
    qual = mt["quality"]
    plant = mt["clip_probs"][:, :12].sum(1)
    fx = P.stack_features(Pm, ens, cand, kl, ks, CLS_CROP, qual, plant)
    return {"y": mt["labels"].astype(int), "cand": cand, "ens": ens, "Pm": Pm, "fx": fx, "knn_labels": kl, "knn_sims": ks, "quality": qual, "plant": plant,
            "dataset": mt["dataset"], "dom": ks[:, :5].mean(1), "lab_sim": None}


def quality_fail(b):
    return (b["quality"][:, 0] < Q_MIN_SIDE) | (b["quality"][:, 1] < Q_SHARP) | (b["quality"][:, 2] < Q_DARK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs=3, required=True, metavar=("VIT", "MNV2", "CNN"))
    ap.add_argument("--space", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--target", type=float, default=0.97)
    ap.add_argument("--min-confirmed", type=int, default=60)
    ap.add_argument("--retention", type=float, default=0.99)
    ap.add_argument("--neg-cap", type=float, default=0.01)
    args = ap.parse_args()
    mids = args.models
    yv = meta("rw_val_policy")["labels"].astype(int)
    # ---- 1. view, temperatures, decoding from rw_val_policy
    view = "tta_flip"
    temps = [M.fit_temperature(view_logits(feats("rw_val_policy", m), view), yv) for m in mids]
    single_acc = [float((view_logits(feats("rw_val_policy", m), view).argmax(1) == yv).mean()) for m in mids]
    options = {}
    for v in ("full", "tta_flip"):
        t_v = [M.fit_temperature(view_logits(feats("rw_val_policy", m), v), yv) for m in mids]
        _, ens = P.ensemble([view_logits(feats("rw_val_policy", m), v) for m in mids], t_v)
        for mode in ("flat", "crop_first"):
            options[f"{v}|{mode}"] = float((P.decode(ens, CLS_CROP, mode) == yv).mean())
    best = max(options, key=lambda k: (options[k], k.startswith("tta"), k.endswith("flat")))
    view, mode = best.split("|")
    temps = [M.fit_temperature(view_logits(feats("rw_val_policy", m), view), yv) for m in mids]
    print("val_policy accuracy of options:", {k: round(v, 4) for k, v in options.items()}, "-> chosen", best, "| single models", [round(a, 4) for a in single_acc])
    # ---- 2. reference index
    Rem = np.concatenate([embed(s, args.space) for s in ("pv_ref", "rw_train")])
    Rlab = np.concatenate([meta(s)["labels"].astype(int) for s in ("pv_ref", "rw_train")])
    n_lab_ref = len(meta("pv_ref")["labels"])
    B = {s: build_bundle(s, mids, args.space, Rem, Rlab, temps, view, mode, None) for s in EVAL_SETS}
    # laboratory-likeness: mean similarity of the 5 nearest PlantVillage references
    Rlab_only = embed("pv_ref", args.space)
    for s, b in B.items():
        b["lab_sim"] = np.sort(embed(s, args.space) @ Rlab_only.T, axis=1)[:, -5:].mean(1)
    v = B["rw_val_policy"]
    rep = {"tag": args.tag, "models": mids, "space": args.space, "view": view, "decoding": mode, "temperatures": dict(zip(mids, temps)), "val_policy_options": options,
           "sizes": {s: int(len(b["y"])) for s, b in B.items()}, "target_precision_on_validation": args.target}
    # ---- 3. gates (development data only)
    rep["val_policy_candidate_accuracy"] = float((v["cand"] == v["y"]).mean())
    pv = B["pv_val"]
    lab_thr = float(np.percentile(pv["lab_sim"], 5))
    dev_neg = [B["unsup_dev"], B["unrel_dev"]]
    plant_thr_candidates = np.unique(np.round(v["plant"], 4))
    plant_thr = float(np.percentile(v["plant"], 100 * (1 - args.retention)))
    dom_thr = float(np.percentile(v["dom"], 100 * (1 - args.retention)))
    gates = {"min_side": Q_MIN_SIDE, "min_sharpness": Q_SHARP, "min_brightness": Q_DARK, "plant_prob": plant_thr, "domain_similarity": dom_thr, "lab_like": lab_thr,
             "retention_target_for_plant_and_domain": args.retention}
    rep["gates"] = gates

    def gate(b):
        q = quality_fail(b)
        non_plant = ~q & (b["plant"] < plant_thr)
        ood = ~q & ~non_plant & (b["dom"] < dom_thr)
        return q, non_plant, ood

    # ---- 4. stacker on development data
    vsup_mask = np.ones(len(v["y"]), bool)
    v_ok = ~np.any(gate(v), axis=0)                                     # images that pass the gates are the ones the verifier sees
    dev_correct = (v["cand"] == v["y"]).astype(int)
    Xs = [v["fx"][v_ok]]
    ys = [dev_correct[v_ok]]
    ws = [np.ones(v_ok.sum())]
    neg_scores_src = []
    for nb in dev_neg:
        ok = ~np.any(gate(nb), axis=0)
        neg_scores_src.append(nb["fx"][ok])
    Xneg = np.concatenate(neg_scores_src) if neg_scores_src else np.zeros((0, v["fx"].shape[1]))
    # unsupported images count as 25 % of the total training weight
    w_neg = (0.25 / 0.75) * v_ok.sum() / max(len(Xneg), 1)
    X = np.concatenate([Xs[0], Xneg])
    y = np.concatenate([ys[0], np.zeros(len(Xneg), int)])
    w = np.concatenate([ws[0], np.full(len(Xneg), w_neg)])
    cls_ok = np.zeros(len(CLASSES), bool)
    train_counts = np.bincount(meta("rw_train")["labels"].astype(int), minlength=len(CLASSES))
    cls_ok = train_counts >= 20
    rep["classes_confirmable_from_real_world_photographs"] = [c for c, ok in zip(CLASSES, cls_ok) if ok]
    rep["classes_never_confirmed_from_real_world_photographs"] = [c for c, ok in zip(CLASSES, cls_ok) if not ok]
    # 5-fold out-of-fold scores
    oof = np.zeros(len(X))
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr], sample_weight=w[tr])
        oof[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
    n_sup = len(Xs[0])
    oof_sup, oof_neg = oof[:n_sup], oof[n_sup:]
    cand_ok_cls = cls_ok[v["cand"][v_ok]]
    oof_sup_eff = np.where(cand_ok_cls, oof_sup, -1.0)
    thr = P.choose_threshold(oof_sup_eff, dev_correct[v_ok].astype(bool), None, args.target, args.min_confirmed, args.neg_cap, np.where(cls_ok[np.concatenate([nb['cand'][~np.any(gate(nb), axis=0)] for nb in dev_neg])], oof_neg, -1.0))
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y, sample_weight=w)
    rep["stacker"] = {"features": P.FEATURE_NAMES, "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
                      "n_supported_train": int(n_sup), "n_unsupported_train": int(len(Xneg)), "oof_threshold_choice": thr}
    if thr is None:
        print("NO threshold reached the validation precision target with enough confirmed images")
        rep["field_tier_enabled"] = False
        thr_val = 2.0
    else:
        rep["field_tier_enabled"] = True
        thr_val = thr["threshold"]
        print("validation (out-of-fold):", {k: round(x, 4) if isinstance(x, float) else x for k, x in thr.items()})
    # laboratory rule (from pv_val; same rule shape as the original system)
    def lab_rule(b, conf_min=0.99, share_min=0.9):
        agree = (b["Pm"].argmax(2) == b["cand"][None, :]).sum(0) == len(mids)
        return agree & (b["fx"][:, P.FEATURE_NAMES.index("vis_share")] >= share_min) & (b["ens"][np.arange(len(b["cand"])), b["cand"]] >= conf_min)
    lab_cov = float((lab_rule(pv) & (pv["lab_sim"] >= lab_thr)).mean())
    lab_prec = float(((pv["cand"] == pv["y"])[lab_rule(pv) & (pv["lab_sim"] >= lab_thr)]).mean())
    rep["laboratory_tier_on_pv_val"] = {"coverage": lab_cov, "precision": lab_prec}

    def decide(b):
        q, npl, ood = gate(b)
        sc_ = lr.predict_proba(sc.transform(b["fx"]))[:, 1]
        lab_like = b["lab_sim"] >= lab_thr
        confirm_field = (sc_ >= thr_val) & cls_ok[b["cand"]]
        confirm_lab = lab_rule(b) & lab_like
        conf = ~q & ~npl & ~ood & (confirm_lab | confirm_field)
        status = np.where(q | npl | ood, "REJECTED", np.where(conf, "CONFIRMED", "UNCERTAIN"))
        return status, sc_, q, npl, ood

    # ---- 5. final application, once
    out = {}
    for s in EVAL_SETS:
        b = B[s]
        status, sc_, q, npl, ood = decide(b)
        correct = b["cand"] == b["y"]
        n = len(status)
        r = {"n": n, "CONFIRMED": M.rate((status == "CONFIRMED").sum(), n), "UNCERTAIN": M.rate((status == "UNCERTAIN").sum(), n), "REJECTED": M.rate((status == "REJECTED").sum(), n),
             "rejected_by": {"quality": int(q.sum()), "non_plant": int(npl.sum()), "domain": int(ood.sum())}}
        if s.startswith(("rw_", "pv_")):
            cm = status == "CONFIRMED"
            r["candidate_accuracy_all"] = M.rate(correct.sum(), n)
            r["accuracy_of_confirmed"] = M.rate((correct & cm).sum(), int(cm.sum()))
            r["false_confirmation_rate_among_confirmed"] = M.rate(((~correct) & cm).sum(), int(cm.sum()))
            r["false_confirmations_over_all_images"] = M.rate(((~correct) & cm).sum(), n)
            r["accuracy_of_unconfirmed_candidates"] = M.rate((correct & ~cm).sum(), int((~cm).sum()))
            r["false_rejection_rate"] = M.rate((status == "REJECTED").sum(), n)
            passed = status != "REJECTED"
            r["candidate_accuracy_among_non_rejected"] = M.rate((correct & passed).sum(), int(passed.sum()))
            if s in ("rw_test",):
                ds = b["dataset"]
                r["per_dataset"] = {d: {"n": int((ds == d).sum()), "CONFIRMED": M.rate((cm & (ds == d)).sum(), int((ds == d).sum())),
                                        "accuracy_of_confirmed": M.rate((correct & cm & (ds == d)).sum(), int((cm & (ds == d)).sum()))} for d in sorted(set(ds))}
                r["per_class_confirmed"] = {}
                for c, name in enumerate(CLASSES):
                    mm = b["y"] == c
                    if mm.any():
                        r["per_class_confirmed"][name] = {"n": int(mm.sum()), "CONFIRMED": M.rate((cm & mm).sum(), int(mm.sum())), "accuracy_of_confirmed": M.rate((correct & cm & mm).sum(), int((cm & mm).sum()))}
                r["per_crop_confirmed"] = {}
                crop_of = CLS_CROP[b["y"]]
                for ci in sorted(set(crop_of)):
                    mm = crop_of == ci
                    r["per_crop_confirmed"][int(ci)] = {"n": int(mm.sum()), "CONFIRMED": M.rate((cm & mm).sum(), int(mm.sum())), "accuracy_of_confirmed": M.rate((correct & cm & mm).sum(), int((cm & mm).sum()))}
                conf_ = b["ens"][np.arange(n), b["cand"]]
                r["calibration_of_ensemble_candidate"] = {"ece": M.ece(conf_, correct.astype(float)), "reliability_bins": M.reliability_bins(conf_, correct.astype(float))}
                r["score_distribution"] = {"stacker_score_mean_correct": float(sc_[correct].mean()), "stacker_score_mean_wrong": float(sc_[~correct].mean())}
        else:
            r["false_acceptance_rate"] = M.rate((status == "CONFIRMED").sum(), n)
        out[s] = r
    rep["results"] = out
    rep["gates_note"] = "Gate thresholds: plant / domain at the 1 % quantile of supported validation photographs; quality thresholds from ml/ood/quality_study.py (unchanged)."
    (REPORTS / f"policy_{args.tag}.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    t = out["rw_test"]
    print(f"\nrw_test n={t['n']}: candidate acc {M.fmt(t['candidate_accuracy_all'])}")
    print(f"  CONFIRMED {M.fmt(t['CONFIRMED'])} | accuracy of confirmed {M.fmt(t['accuracy_of_confirmed'])}")
    print(f"  UNCERTAIN {M.fmt(t['UNCERTAIN'])} | REJECTED {M.fmt(t['REJECTED'])}  by {t['rejected_by']}")
    for s in ("unsup_test", "unrel_test"):
        print(f"{s}: false acceptance {M.fmt(out[s]['false_acceptance_rate'])}; rejected {M.fmt(out[s]['REJECTED'])}")
    print(f"pv_test: confirmed {M.fmt(out['pv_test']['CONFIRMED'])}; accuracy of confirmed {M.fmt(out['pv_test']['accuracy_of_confirmed'])}")


if __name__ == "__main__":
    main()
