"""
risk_coverage.py -- selective accuracy vs coverage (accuracy, coverage and the rate of UNCERTAIN / REJECTED always together).
For each policy (ViT v3, ViT v2, v2+v3 vote, MobileNetV2 v3): tau(P) = smallest calibrated confidence whose precision on `v3_val_policy` is >= P (val_policy only); applied to the development set `v3_dev_test`
(NOT independent): coverage, accuracy among the covered, macro-F1 among the covered, share rejected by the quality / plant-presence gates; plus the area under the risk-coverage curve (AURC).
    python -m ml.realworld.v4.risk_coverage
"""
import json

import numpy as np

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld import metrics as M
from ml.realworld.evaluate_models import NC
from ml.realworld.v3 import evaluate_v3 as E

OUT = PROJECT_ROOT / "ml" / "reports" / "realworld_v4"
TAGS = [("vit_v3", "ViT-B/16 v3"), ("vit_v2", "ViT-B/16 v2"), ("vit_v2v3", "ViT v2 + v3 vote"), ("mnv2_v3", "MobileNetV2 v3")]
TARGETS = (0.90, 0.925, 0.95, 0.97)


def main():
    res = {}
    for tag, name in TAGS:
        pol = json.load(open(E.REP / f"policy_{tag}.json"))
        vp = E.load("v3_val_policy", pol["models"], pol["view"])
        dv = E.load("v3_dev_test", pol["models"], pol["view"])
        Pv, cv, pv, _ = E.states(vp, pol["temperatures"], pol["tau"])
        Pd, cd, pd_, std = E.states(dv, pol["temperatures"], pol["tau"])
        ok_v = ~E.rejected(vp)
        ok_d = ~E.rejected(dv)
        correct_v, correct_d = pv == vp["y"], pd_ == dv["y"]
        rows = []
        for P in TARGETS:
            tau = E.choose_tau(cv, correct_v, ~ok_v, P, 40)
            if tau is None:
                rows.append({"target_precision": P, "tau": None})
                continue
            sel = ok_d & (cd >= tau)
            n = len(cd)
            pr = M.prf(dv["y"][sel], pd_[sel], NC) if sel.sum() else None
            rows.append({"target_precision": P, "tau": tau, "coverage": M.rate(int(sel.sum()), n), "accuracy_among_covered": M.rate(int(correct_d[sel].sum()), int(sel.sum())),
                         "macro_f1_among_covered": pr["macro_f1"] if pr else None, "uncertain_share": float(((~sel) & ok_d).mean()), "rejected_share": float((~ok_d).mean())})
        # AURC over all non-rejected development photographs ordered by confidence
        o = np.argsort(-cd[ok_d])
        err = (~correct_d[ok_d])[o]
        aurc = float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))
        res[tag] = {"name": name, "n_dev": len(cd), "overall_accuracy": M.rate(int(correct_d.sum()), len(cd)), "aurc_error": aurc, "points": rows}
    json.dump(res, open(OUT / "risk_coverage.json", "w"), indent=1, default=float)
    for tag, r in res.items():
        print(f"{r['name']}: overall dev accuracy {100 * r['overall_accuracy']['rate']:.1f}% ; AURC (mean error over the risk-coverage curve) {100 * r['aurc_error']:.1f}%")
        for p in r["points"]:
            if p["tau"] is None:
                print(f"   target precision {p['target_precision']}: not reachable with >= 40 images on val_policy")
            else:
                print(f"   precision target {p['target_precision']:.3f} (tau {p['tau']:.3f}): coverage {100 * p['coverage']['rate']:.1f}% ({p['coverage']['k']}/{p['coverage']['n']}), accuracy among covered {100 * p['accuracy_among_covered']['rate']:.1f}% "
                      f"(CI {100 * p['accuracy_among_covered']['ci95'][0]:.1f}-{100 * p['accuracy_among_covered']['ci95'][1]:.1f}), macro-F1 among covered {p['macro_f1_among_covered']:.3f}, uncertain {100 * p['uncertain_share']:.1f}%, rejected {100 * p['rejected_share']:.1f}%")


if __name__ == "__main__":
    main()
