"""
crop_calibration.py -- does crop-specific confidence calibration help? (V6, objective B)

The served fusion uses ONE global temperature per model.  Per-crop ECE of the single ViT reached 0.16-0.18 for corn and peach, so a per-crop temperature on the FUSED log-scores was fitted on
v3_val_policy (crops with >= 40 validation photographs get their own temperature, the rest the global one, all grouped by the PREDICTED crop, which is known at serving time) and compared with the
global one on v3_dev_test: expected calibration error overall and per crop, and the CONFIRMED trade-off (threshold re-fitted with the evaluate_v3 rule, precision >= 0.95 on val_policy).
Adoption rule: ECE must improve AND accuracy-among-CONFIRMED must not fall AND coverage must not fall.  Writes ml/reports/v6/crop_calibration.json.
    python -m ml.realworld.v6.crop_calibration
"""
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.evaluate_models import CLS_CROP, CROPS
from ml.realworld.v6.posthoc import Methods, ece, load

MIN_N = 40


def main():
    V, T, R = load("v3_val_policy"), load("v3_dev_test"), load("v3_train")
    M = Methods(R)
    for D in (V, T):
        M.prepare(D)
    sv, st = M.score(V, a=0.7), M.score(T, a=0.7)            # fused log-scores (a = 0.7, the served weights)

    def nll(T_, s, y):
        return -log_softmax(s / T_, axis=1)[np.arange(len(y)), y].mean()

    g = minimize_scalar(lambda t: nll(t, sv, V["y"]), bounds=(0.4, 3.0), method="bounded").x
    pv_crop = CLS_CROP[sv.argmax(1)]
    temps = {}
    for c in range(len(CROPS)):
        m = pv_crop == c
        temps[c] = float(minimize_scalar(lambda t: nll(t, sv[m], V["y"][m]), bounds=(0.4, 3.0), method="bounded").x) if m.sum() >= MIN_N else float(g)

    def conf_of(s, crop_specific):
        pc = CLS_CROP[s.argmax(1)]
        t = np.array([temps[c] for c in pc]) if crop_specific else np.full(len(s), g)
        return softmax(s / t[:, None], axis=1).max(1)

    out = {"global_temperature": round(float(g), 3), "per_crop_temperature": {CROPS[c]: round(t, 3) for c, t in temps.items()}, "min_val_n_for_own_temperature": MIN_N}
    for name, cs in (("global", False), ("per_crop", True)):
        cv, ct = conf_of(sv, cs), conf_of(st, cs)
        okv, okt = sv.argmax(1) == V["y"], st.argmax(1) == T["y"]
        tau = None
        for t in np.unique(np.round(np.concatenate([cv, [1.0]]), 4)):
            sel = cv >= t
            if sel.sum() >= 40 and okv[sel].mean() >= 0.95:
                tau = float(t)
                break
        conf = ct >= tau
        pc = CLS_CROP[st.argmax(1)]
        per = {CROPS[c]: round(ece(ct[pc == c], okt[pc == c].astype(float)), 3) for c in range(len(CROPS)) if (pc == c).sum() >= 30}
        out[name] = {"dev_test_ece": round(ece(ct, okt.astype(float)), 4), "dev_test_ece_by_predicted_crop": per, "worst_crop_ece": max(per.values()), "tau": tau,
                     "coverage_before_gates": round(float(conf.mean()), 4), "accuracy_among_confirmed_before_gates": round(float(okt[conf].mean()), 4), "n_confirmed": int(conf.sum())}
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "dev_test_ece_by_predicted_crop"}))
    gl, pcs = out["global"], out["per_crop"]
    out["adopt"] = bool(pcs["dev_test_ece"] < gl["dev_test_ece"] and pcs["accuracy_among_confirmed_before_gates"] >= gl["accuracy_among_confirmed_before_gates"] and pcs["coverage_before_gates"] >= gl["coverage_before_gates"])
    print("adopt:", out["adopt"])
    json.dump(out, open(PROJECT_ROOT / "ml" / "reports" / "v6" / "crop_calibration.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
