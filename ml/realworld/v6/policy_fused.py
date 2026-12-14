"""
policy_fused.py -- V6: does the validated ViT + MobileNetV2 fusion improve accuracy AND coverage WITHOUT unsafe confirmations?

For three candidate decision functions (all fitted on v3_val_policy only; all thresholds re-fitted with the SAME rule as ml/realworld/v3/evaluate_v3.py):
    baseline   ViT-B/16 v3 alone                                   (the served rule)
    fusion     0.7 * log p_vit + 0.3 * log p_mnv2                  (calibrated, log-linear; weight chosen on val_policy by ml.realworld.v6.posthoc)
    fusion+    fusion + class-prior correction + kNN blend          (a=0.6, tau=0.5, b=0.5 from posthoc H6)
the CONFIRMED threshold is the smallest confidence with precision >= 0.95 on val_policy (>= 40 confirmed) and <= 5 % / 2 % CONFIRMED among the unsupported-crop / unrelated DEVELOPMENT halves.
Reported on dev_test (development, not independent): accuracy, macro-F1, CONFIRMED coverage, accuracy among CONFIRMED, with and without the two veto-only safety gates, and the false-CONFIRMED rate on the
unsupported / unrelated TEST halves and on the independent unsupported-crop test set.  Writes ml/reports/v6/policy_fused.json.
    python -m ml.realworld.v6.policy_fused
"""
import json

import numpy as np
from scipy.special import softmax

from backend.services.domain_gates import V3Gates
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.ood.plant_presence import group_scores
from ml.realworld.evaluate_models import CLASSES, CLS_CROP, NC
from ml.realworld.v6.posthoc import MNV, TEMP, VIT, Methods, load, metrics

CFG = json.load(open(PROJECT_ROOT / "backend" / "analysis_config_v3.json", encoding="utf-8"))
VCFG = json.load(open(PROJECT_ROOT / "backend" / "validation_artifacts" / "validation_config.json", encoding="utf-8"))
G = CFG["v3_policy"]["gates"]
MIN_SIDE, SHARP, DARK, PLANT_T = VCFG["quality"]["min_side"], VCFG["quality"]["min_sharpness"], VCFG["quality_dark"]["min_brightness"], VCFG["clip"]["thresholds"]["plant_prob"]
CANDS = {"baseline": dict(a=1.0), "fusion": dict(a=0.7), "fusion_plus": dict(a=0.6, tau=0.5, b=0.5)}


def rejected(D):
    q = D["q"]
    return (q[:, 0] < MIN_SIDE) | (q[:, 1] < SHARP) | (q[:, 2] < DARK) | (group_scores(D["clip_probs"])["plant"] < PLANT_T)


def main():
    V, T = load("v3_val_policy"), load("v3_dev_test")
    R = load("v3_train")
    M = Methods(R)
    names = ("unsup_dev", "unrel_dev", "unsup_test", "unrel_test", "v4_unsupcrop_test")
    NEG = {n: load(n) for n in names}
    for D in [V, T] + list(NEG.values()):
        M.prepare(D)
    gates = V3Gates(PROJECT_ROOT / "backend" / G["assets"], G["delta_a_crop_agreement"], G["delta_b_class_similarity"], CLS_CROP, k=G["k"])
    out = {"note": "development data; thresholds fitted on v3_val_policy + unsupported/unrelated DEV halves; test halves untouched until reporting"}

    def conf_pred(D, kw):
        P = softmax(M.score(D, **kw), axis=1)
        return P.max(1), P.argmax(1)

    def gate_ok(D, pred, idx):
        ok = np.ones(len(pred), bool)
        for i in idx:
            ok[i] = gates.check(D["clip_emb"][i], D[VIT + "_feat"][i], int(pred[i]))[0]
        return ok

    for name, kw in CANDS.items():
        cv, pv = conf_pred(V, kw)
        okv = ~rejected(V)
        negd = {n: (conf_pred(NEG[n], kw)[0], ~rejected(NEG[n])) for n in ("unsup_dev", "unrel_dev")}
        tau = None
        for t in np.unique(np.round(np.concatenate([cv[okv], [1.0]]), 4)):
            sel = okv & (cv >= t)
            fa_u = (negd["unsup_dev"][1] & (negd["unsup_dev"][0] >= t)).mean()
            fa_r = (negd["unrel_dev"][1] & (negd["unrel_dev"][0] >= t)).mean()
            if sel.sum() >= 40 and (pv[sel] == V["y"][sel]).mean() >= 0.95 and fa_u <= 0.05 and fa_r <= 0.02:
                tau = float(t)
                break
        res = {"params": kw, "tau": tau}
        if tau is None:
            out[name] = res
            continue
        ct, pt = conf_pred(T, kw)
        rej = rejected(T)
        conf_sel = (~rej) & (ct >= tau)
        gok = gate_ok(T, pt, np.where(conf_sel)[0])
        conf_g = conf_sel & gok
        correct = pt == T["y"]
        m = metrics(T["y"], pt)
        n = len(pt)
        res["dev_test"] = {"accuracy": round(m["acc"], 4), "macro_f1": round(m["macro_f1"], 4), "rejected_by_quality_or_plant_gate": round(float(rej.mean()), 4),
                           "confirmed_coverage_before_gates": round(float(conf_sel.mean()), 4), "accuracy_among_confirmed_before_gates": round(float(correct[conf_sel].mean()), 4) if conf_sel.any() else None,
                           "confirmed_coverage_with_gates": round(float(conf_g.mean()), 4), "accuracy_among_confirmed_with_gates": round(float(correct[conf_g].mean()), 4) if conf_g.any() else None,
                           "n_confirmed_with_gates": int(conf_g.sum()), "correct_and_confirmed_with_gates": round(float((correct & conf_g).mean()), 4)}
        res["false_confirmed"] = {}
        for nm in ("unsup_test", "unrel_test", "v4_unsupcrop_test"):
            D = NEG[nm]
            c, p = conf_pred(D, kw)
            sel = (~rejected(D)) & (c >= tau)
            g = sel & gate_ok(D, p, np.where(sel)[0])
            res["false_confirmed"][nm] = {"n": int(len(c)), "before_gates": round(float(sel.mean()), 4), "with_gates": round(float(g.mean()), 4)}
        out[name] = res
        print(name, json.dumps(res["dev_test"]), json.dumps(res["false_confirmed"]), "tau", tau, flush=True)
    json.dump(out, open(PROJECT_ROOT / "ml" / "reports" / "v6" / "policy_fused.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
