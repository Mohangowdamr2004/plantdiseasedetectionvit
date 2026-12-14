"""
unsupported_detector.py -- V7 experiment E4: can an "unsupported crop" label be shown honestly for NON-confirmed photographs?

Hypothesis: a small logistic model on signals the pipeline already computes (fused confidence, margin, model agreement, CLIP crop agreement, class similarity to training images) separates
photographs of plants outside the 14 supported crops from in-scope field photographs well enough to name the tier "Unsupported crop".
Fit: v3_val_policy (in-scope, label 0) vs v4_unsupcrop_dev (label 1) -- both development sets.  Report ONCE: v3_dev_test vs v4_unsupcrop_test (crops disjoint from the dev crops).
Operating point rule (declared in advance): the highest detection rate with <= 5 % of in-scope, not-rejected photographs flagged on the FIT data; adopt only if on the report data
AUC >= 0.85 AND detection >= 40 % AND in-scope flag rate <= 7 %.  Writes ml/reports/v7/unsupported_detector.json.
"""
import json

import numpy as np
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from backend.services.domain_gates import V3Gates
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.evaluate_models import CLS_CROP
from ml.realworld.v6.policy_fused import G, rejected
from ml.realworld.v6.posthoc import CFG, MNV, TEMP, VIT, load

W, TAU = CFG["fusion"]["weights"], CFG["fusion"]["tau"]


def feats(D, gates):
    lv, lm = log_softmax(D[VIT] / TEMP[VIT], 1), log_softmax(D[MNV] / TEMP[MNV], 1)
    P = softmax(W[VIT] * lv + W[MNV] * lm, 1)
    pred = P.argmax(1)
    s = np.sort(P, 1)
    a = np.array([gates.crop_agreement(D["clip_emb"][i], int(pred[i])) for i in range(len(pred))])
    b = np.array([gates.class_similarity(D[VIT + "_feat"][i], int(pred[i])) for i in range(len(pred))])
    agree = ((lv.argmax(1) == pred) & (lm.argmax(1) == pred)).astype(float)
    ent = -(P * np.log(np.clip(P, 1e-9, 1))).sum(1)
    X = np.stack([P.max(1), s[:, -1] - s[:, -2], agree, np.log(np.clip(a, 1e-4, 1)), b, ent], 1)
    return X, ~rejected(D)


def main():
    gates = V3Gates(PROJECT_ROOT / "backend" / G["assets"], G["delta_a_crop_agreement"], G["delta_b_class_similarity"], CLS_CROP, k=G["k"])
    sets = {n: load(n) for n in ("v3_val_policy", "v4_unsupcrop_dev", "v3_dev_test", "v4_unsupcrop_test")}
    F = {n: feats(D, gates) for n, D in sets.items()}
    Xi, mi = F["v3_val_policy"]
    Xu, mu = F["v4_unsupcrop_dev"]
    X = np.concatenate([Xi[mi], Xu[mu]])
    y = np.concatenate([np.zeros(mi.sum()), np.ones(mu.sum())])
    mean, sd = X.mean(0), X.std(0) + 1e-9
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((X - mean) / sd, y)
    score = lambda Z: clf.decision_function((Z - mean) / sd)  # noqa: E731
    s_in_fit = score(Xi[mi])
    thr = float(np.quantile(s_in_fit, 0.95))
    out = {"n_fit": {"in_scope": int(mi.sum()), "unsupported": int(mu.sum())}, "threshold_from_fit_95pct_in_scope": thr, "features": ["fused_conf", "margin", "models_agree", "log_crop_agreement", "class_similarity", "entropy"],
           "coef": [round(float(c), 3) for c in clf.coef_[0]]}
    Ti, mti = F["v3_dev_test"]
    Tu, mtu = F["v4_unsupcrop_test"]
    si, su = score(Ti[mti]), score(Tu[mtu])
    out["report"] = {"n_in_scope_not_rejected": int(mti.sum()), "n_unsupported_not_rejected": int(mtu.sum()),
                     "auc": round(float(roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(su))], np.r_[si, su])), 4),
                     "in_scope_flag_rate": round(float((si > thr).mean()), 4), "unsupported_detection_rate": round(float((su > thr).mean()), 4)}
    # baselines: a single raw signal
    for nm, j in (("fused_conf", 0), ("log_crop_agreement", 3), ("class_similarity", 4)):
        v = np.r_[Ti[mti][:, j], Tu[mtu][:, j]]
        out["report"][f"auc_single_{nm}"] = round(float(max(roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(su))], v), 1 - roc_auc_score(np.r_[np.zeros(len(si)), np.ones(len(su))], v))), 4)
    r = out["report"]
    out["adopted"] = bool(r["auc"] >= 0.85 and r["unsupported_detection_rate"] >= 0.40 and r["in_scope_flag_rate"] <= 0.07)
    (PROJECT_ROOT / "ml/reports/v7/unsupported_detector.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
