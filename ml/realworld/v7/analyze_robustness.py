"""
analyze_robustness.py -- turns ml/reports/v7/robustness/logits_*.npz into ml/reports/v7/robustness_results.json (+ a markdown table).

Per condition: accuracy / macro-F1 of ViT, MobileNetV2 and the V6 fusion (calibrated log-linear, weights 0.7/0.3, same temperatures as the served config; single full view),
paired-bootstrap 95 % CI of the accuracy change versus the SAME models on clean pixels, ECE of the fusion, and the safety-relevant number: among photographs whose fused
confidence reaches the served threshold tau, the share that are WRONG (a degraded photograph must not produce confident wrong answers).  Quality / plant gates are not re-applied
here (they need CLIP): the confirmed-like figures are therefore an UPPER bound on confident output and are labelled "confident (>= tau, before gates)".
"""
import json

import numpy as np
from scipy.special import log_softmax, softmax

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.evaluate_models import CLS_CROP
from ml.realworld.v6.posthoc import CFG, MNV, TEMP, VIT, ece, load, metrics

REP = PROJECT_ROOT / "ml" / "reports" / "v7"
W = CFG["fusion"]["weights"]
TAU = CFG["fusion"]["tau"]
rng = np.random.default_rng(20261117)
LAB_SOURCES = None


def fuse(zv, zm):
    return softmax(W[VIT] * log_softmax(zv / TEMP[VIT], 1) + W[MNV] * log_softmax(zm / TEMP[MNV], 1), axis=1)


def boot(c0, c1, n=2000):
    idx = rng.integers(0, len(c0), (n, len(c0)))
    d = (c1[idx] - c0[idx]).mean(1)
    return [round(float(np.quantile(d, .025)), 4), round(float(np.quantile(d, .975)), 4)]


def main():
    D = load("v3_dev_test")
    y = D["y"]
    clean = np.load(REP / "robustness" / "logits_clean.npz")
    P0 = {"vit": clean[VIT].argmax(1), "mnv2": clean[MNV].argmax(1), "fusion": fuse(clean[VIT], clean[MNV]).argmax(1)}
    out = {"set": "v3_dev_test (development, n=%d, SYNTHETIC perturbations of real photographs; not field data)" % len(y), "tau": TAU, "conditions": {}}
    for f in sorted((REP / "robustness").glob("logits_*.npz")):
        cond = f.stem.replace("logits_", "")
        L = np.load(f)
        Pf = fuse(L[VIT], L[MNV])
        pred = {"vit": L[VIT].argmax(1), "mnv2": L[MNV].argmax(1), "fusion": Pf.argmax(1)}
        row = {}
        for k, p in pred.items():
            m = metrics(y, p)
            c0, c1 = (P0[k] == y).astype(float), (p == y).astype(float)
            row[k] = {"accuracy": round(m["acc"], 4), "macro_f1": round(m["macro_f1"], 4), "delta_vs_clean": round(float(c1.mean() - c0.mean()), 4),
                      "delta_ci95": boot(c0, c1) if cond != "clean" else [0, 0], "crop_level_accuracy": round(float((CLS_CROP[p] == CLS_CROP[y]).mean()), 4)}
        conf = Pf.max(1)
        ok = pred["fusion"] == y
        sel = conf >= TAU
        row["fusion_confidence"] = {"ece": round(ece(conf, ok.astype(float)), 4), "mean_confidence": round(float(conf.mean()), 4),
                                    "confident_ge_tau_share": round(float(sel.mean()), 4),
                                    "accuracy_among_confident": round(float(ok[sel].mean()), 4) if sel.any() else None,
                                    "wrong_and_confident_share_of_all": round(float((sel & ~ok).mean()), 4)}
        row["agreement_vit_mnv2"] = round(float((pred["vit"] == pred["mnv2"]).mean()), 4)
        out["conditions"][cond] = row
    (REP / "robustness_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    lines = ["| Condition | ViT acc | MNv2 acc | Fusion acc | Fusion delta vs clean (95 % CI) | Fusion macro-F1 | ECE | confident >= tau (share) | accuracy of confident | wrong & confident |", "|---|---|---|---|---|---|---|---|---|---|"]
    for cond, r in out["conditions"].items():
        c = r["fusion_confidence"]
        lines.append(f"| {cond} | {r['vit']['accuracy']*100:.1f} | {r['mnv2']['accuracy']*100:.1f} | {r['fusion']['accuracy']*100:.1f} | {r['fusion']['delta_vs_clean']*100:+.1f} ({r['fusion']['delta_ci95'][0]*100:+.1f}, {r['fusion']['delta_ci95'][1]*100:+.1f}) | "
                     f"{r['fusion']['macro_f1']*100:.1f} | {c['ece']:.3f} | {c['confident_ge_tau_share']*100:.1f} % | {(c['accuracy_among_confident'] or 0)*100:.1f} % | {c['wrong_and_confident_share_of_all']*100:.2f} % |")
    (REP / "robustness_table.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
