"""
policy_tta.py -- V7 experiment E3 (second half): if crop-view TTA is adopted for ACCURACY it must also keep the confirmation rule safe.

The confirmation threshold tau is re-fitted for the new fused score with exactly the V6 rule (policy_fused.py): the smallest confidence with precision >= 0.95 on v3_val_policy
(>= 40 confirmed) and <= 5 % / 2 % CONFIRMED among the unsupported / unrelated DEVELOPMENT halves.  Then, on the TEST halves and the independent unsupported-crop photographs,
the same quantities as V6 are reported with and without the two veto-only safety gates.

Declared adoption rule (before the run): adopt the crop-view fusion only if
  (1) analyze_tta adopted it for accuracy,
  (2) confirmed coverage with gates is not more than 0.5 points below V6 (15.11 %) and accuracy among confirmed >= 97 %,
  (3) false-CONFIRMED with gates on v4_unsupcrop_test <= 1.25 %, on unsup_test <= 4.1 %, on unrel_test <= 1.2 %   (V6: 0.83 / 3.09 / 0.67 %),
  (4) the fused score stays calibrated: ECE on dev_test <= 0.05 (V6 0.027).
Writes ml/reports/v7/policy_tta.json.
"""
import json

import numpy as np
from scipy.special import log_softmax, softmax

from backend.services.domain_gates import V3Gates
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.evaluate_models import CLS_CROP
from ml.realworld.v6.policy_fused import G, rejected
from ml.realworld.v6.posthoc import CFG, MNV, TEMP, VIT, ece, load, metrics
from ml.realworld.v7.analyze_tta import logits, subset

REP = PROJECT_ROOT / "ml" / "reports" / "v7"
W = CFG["fusion"]["weights"]
VIEWS = ["crop85", "crop70"]


def fused(D, sname, views):
    z = logits(D, sname, views)
    return softmax(W[VIT] * log_softmax(z[VIT] / TEMP[VIT], 1) + W[MNV] * log_softmax(z[MNV] / TEMP[MNV], 1), 1)


def main():
    gates = V3Gates(PROJECT_ROOT / "backend" / G["assets"], G["delta_a_crop_agreement"], G["delta_b_class_similarity"], CLS_CROP, k=G["k"])
    names = {"val": "v3_val_policy", "test": "v3_dev_test", "unsup_dev": "unsup_dev", "unrel_dev": "unrel_dev", "unsup_test": "unsup_test", "unrel_test": "unrel_test", "v4_unsupcrop_test": "v4_unsupcrop_test"}
    D = {}
    for k, v in names.items():
        d_ = load(v)
        f_ = REP / "tta" / f"{v}__crop85.npz"
        if f_.exists() and "idx" in np.load(f_):                  # a seeded random subset was scored for this (large) negative set: V6 and the crop-view rule are both evaluated on it
            d_ = subset(d_, np.load(f_)["idx"])
        D[k] = d_
    out = {"views": ["full"] + VIEWS, "rule": __doc__.split("Declared adoption rule")[1].split("Writes")[0].strip()}
    for label, views in (("v6_served", []), ("crop_tta", VIEWS)):
        P = {k: fused(D[k], names[k], views) for k in D}
        cv, pv = P["val"].max(1), P["val"].argmax(1)
        okv = ~rejected(D["val"])
        neg = {k: (P[k].max(1), ~rejected(D[k])) for k in ("unsup_dev", "unrel_dev")}
        tau = None
        for t in np.unique(np.round(np.concatenate([cv[okv], [1.0]]), 4)):
            sel = okv & (cv >= t)
            if sel.sum() >= 40 and (pv[sel] == D["val"]["y"][sel]).mean() >= 0.95 and (neg["unsup_dev"][1] & (neg["unsup_dev"][0] >= t)).mean() <= 0.05 and (neg["unrel_dev"][1] & (neg["unrel_dev"][0] >= t)).mean() <= 0.02:
                tau = float(t)
                break
        res = {"tau": tau}
        ct, pt = P["test"].max(1), P["test"].argmax(1)
        correct = pt == D["test"]["y"]
        conf = (~rejected(D["test"])) & (ct >= tau)
        gok = np.ones(len(pt), bool)
        for i in np.where(conf)[0]:
            gok[i] = gates.check(D["test"]["clip_emb"][i], D["test"][VIT + "_feat"][i], int(pt[i]))[0]
        cg = conf & gok
        m = metrics(D["test"]["y"], pt)
        res["dev_test"] = {"accuracy": round(m["acc"], 4), "macro_f1": round(m["macro_f1"], 4), "ece": round(ece(ct, correct.astype(float)), 4), "confirmed_coverage_with_gates": round(float(cg.mean()), 4),
                           "accuracy_among_confirmed_with_gates": round(float(correct[cg].mean()), 4), "n_confirmed": int(cg.sum()), "confirmed_coverage_before_gates": round(float(conf.mean()), 4)}
        res["false_confirmed_with_gates"] = {}
        for k in ("unsup_test", "unrel_test", "v4_unsupcrop_test"):
            c, p = P[k].max(1), P[k].argmax(1)
            sel = (~rejected(D[k])) & (c >= tau)
            g = np.ones(len(p), bool)
            for i in np.where(sel)[0]:
                g[i] = gates.check(D[k]["clip_emb"][i], D[k][VIT + "_feat"][i], int(p[i]))[0]
            res["false_confirmed_with_gates"][k] = {"n": int(len(c)), "rate": round(float((sel & g).mean()), 4), "before_gates": round(float(sel.mean()), 4)}
        out[label] = res
        print(label, json.dumps(res))
    a, b = out["v6_served"], out["crop_tta"]
    acc_ok = json.load(open(REP / "tta_results.json", encoding="utf-8"))["adopted"]
    crit = {"1_accuracy_rule_passed": bool(acc_ok),
            "2_coverage_and_precision": bool(b["dev_test"]["confirmed_coverage_with_gates"] >= a["dev_test"]["confirmed_coverage_with_gates"] - 0.005 and b["dev_test"]["accuracy_among_confirmed_with_gates"] >= 0.97),
            "3_false_confirmed": bool(b["false_confirmed_with_gates"]["v4_unsupcrop_test"]["rate"] <= 0.0125 and b["false_confirmed_with_gates"]["unsup_test"]["rate"] <= 0.041
                                      and b["false_confirmed_with_gates"]["unrel_test"]["rate"] <= 0.012),
            "4_calibration": bool(b["dev_test"]["ece"] <= 0.05)}
    out["criteria"] = crit
    out["adopted"] = all(crit.values())
    (REP / "policy_tta.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(crit), "ADOPT" if out["adopted"] else "DO NOT ADOPT")


if __name__ == "__main__":
    main()
