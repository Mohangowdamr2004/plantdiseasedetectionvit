"""
analyze_tta.py -- evaluates the crop-view TTA combinations of ml.realworld.v7.tta_views with the V6 adoption rule (fixed in advance):
adopt only if, with the combination chosen on v3_val_policy, v3_dev_test accuracy of the FUSION improves by >= 1.5 points over the served fusion, the paired-bootstrap 95 % CI of the
difference excludes 0, macro-F1 does not fall, and the val_policy accuracy does not fall.  Writes ml/reports/v7/tta_results.json.
"""
import json

import numpy as np
from scipy.special import log_softmax, softmax

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.v6.posthoc import CFG, MNV, TEMP, VIT, load, metrics

REP = PROJECT_ROOT / "ml" / "reports" / "v7"
W = CFG["fusion"]["weights"]
rng = np.random.default_rng(20261117)
COMBOS = {"served (full + flip)": [], "+ crop85": ["crop85"], "+ crop70": ["crop70"], "+ crop85 + crop70": ["crop85", "crop70"]}


def subset(D, idx):
    """rows `idx` of every per-image array of a cached set (used for the subsampled negative sets of policy_tta)"""
    n = len(D["y"])
    return {k: (v[idx] if hasattr(v, "__len__") and len(v) == n else v) for k, v in D.items()}


def logits(D, sname, views):
    out = {}
    for m in (VIT, MNV):
        zs = [D[m]]
        for v in views:
            L = np.load(REP / "tta" / f"{sname}__{v}.npz")
            zs.append((L[m] + L[m + "_flip"]) / 2)
        out[m] = np.mean(zs, axis=0)
    return out


def served_views():
    """names of the crop views the SERVED fusion uses (config fusion.crop_views, fractions -> 'crop85' ...); [] while the V6 full + flip view is served"""
    return [f"crop{int(round(f * 100))}" for f in (CFG["fusion"].get("crop_views") or [])]


def load_served(sname):
    """a cached set with the seeded subset applied when the crop views were computed on a subset, and its served-view logits {model: logits}"""
    D = load(sname)
    f = REP / "tta" / f"{sname}__crop85.npz"
    if served_views() and f.exists() and "idx" in np.load(f):
        D = subset(D, np.load(f)["idx"])
    return D, logits(D, sname, served_views())


def fused(z):
    return softmax(W[VIT] * log_softmax(z[VIT] / TEMP[VIT], 1) + W[MNV] * log_softmax(z[MNV] / TEMP[MNV], 1), 1)


def main():
    res = {"rule": ">= +1.5 points on dev_test with CI excluding 0, macro-F1 not lower, val_policy accuracy not lower", "combos": {}}
    sets = {s: load(s) for s in ("v3_val_policy", "v3_dev_test")}
    base = {}
    for name, views in COMBOS.items():
        row = {}
        for s, D in sets.items():
            P = fused(logits(D, s, views))
            pred = P.argmax(1)
            m = metrics(D["y"], pred)
            row[s] = {"accuracy": round(m["acc"], 4), "macro_f1": round(m["macro_f1"], 4), "mean_confidence": round(float(P.max(1).mean()), 4)}
            if not views:
                base[s] = pred
            else:
                c0, c1 = (base[s] == D["y"]).astype(float), (pred == D["y"]).astype(float)
                idx = rng.integers(0, len(c0), (2000, len(c0)))
                d = (c1[idx] - c0[idx]).mean(1)
                row[s]["delta_vs_served"] = round(float(c1.mean() - c0.mean()), 4)
                row[s]["delta_ci95"] = [round(float(np.quantile(d, .025)), 4), round(float(np.quantile(d, .975)), 4)]
        res["combos"][name] = row
    best = max((n for n in COMBOS if COMBOS[n]), key=lambda n: res["combos"][n]["v3_val_policy"]["accuracy"])
    r = res["combos"][best]
    res["chosen_on_val_policy"] = best
    ok = (r["v3_dev_test"]["delta_vs_served"] >= 0.015 and r["v3_dev_test"]["delta_ci95"][0] > 0 and r["v3_dev_test"]["macro_f1"] >= res["combos"]["served (full + flip)"]["v3_dev_test"]["macro_f1"]
          and r["v3_val_policy"]["accuracy"] >= res["combos"]["served (full + flip)"]["v3_val_policy"]["accuracy"])
    res["adopted"] = bool(ok)
    (REP / "tta_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
