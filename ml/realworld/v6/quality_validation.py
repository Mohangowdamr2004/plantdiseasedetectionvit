"""
quality_validation.py -- which image-quality signals actually predict classification errors? (V6, objective C)

For the development photographs of v3_val_policy (FIT) and v3_dev_test (REPORT; development, not independent) the new measurements of ml/ood/quality_v6.py are joined with the
brightness / sharpness / resolution / CLIP-leaf measurements cached earlier and with the correctness of the SERVED fused decision (ViT + MobileNetV2 fusion, a = 0.7).
For each candidate signal a flag threshold is chosen on v3_val_policy only (rule: flags 5-30 % of the photographs; keep the threshold with the largest accuracy gap between flagged and
unflagged photographs).  A signal is called VALIDATED (its message may quote a measured effect) only if on dev_test the flagged photographs are less accurate by >= 5 points with a
bootstrap 95 % CI of the gap that excludes 0.  Everything else stays a plain photography tip with no claimed effect, and NOTHING here blocks an image.
Writes ml/reports/v6/quality_validation.json and backend/validation_artifacts/quality_advisory_v6.json.
    python -m ml.realworld.v6.quality_validation
"""
import json
import time

import numpy as np
from PIL import Image
from scipy.special import log_softmax, softmax

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.ood.plant_presence import group_scores
from ml.ood.quality_v6 import measure
from ml.realworld.evaluate_models import feats, meta

CFG = json.load(open(PROJECT_ROOT / "backend" / "analysis_config_v3.json", encoding="utf-8"))
OUT = PROJECT_ROOT / "ml" / "reports" / "v6"
ART = PROJECT_ROOT / "backend" / "validation_artifacts" / "quality_advisory_v6.json"
rng = np.random.default_rng(7)
# candidate flags: (signal name, direction): flagged when value is above ('hi') or below ('lo') the threshold
SIGNALS = [("overexposed_fraction", "hi"), ("dark_fraction", "hi"), ("contrast", "lo"), ("foreground_fraction", "lo"), ("foreground_fraction", "hi"), ("background_clutter", "hi"),
           ("n_subjects", "hi"), ("brightness", "lo"), ("brightness", "hi"), ("sharpness", "lo"), ("sharpness", "hi"), ("min_side", "lo"), ("clip_leaf", "lo"), ("clip_plant", "lo")]


def table(name):
    m = meta(name)
    f = {k: feats(name, k) for k in CFG["fusion"]["weights"]}
    s = 0
    for k, w in CFG["fusion"]["weights"].items():
        s = s + w * log_softmax(((f[k]["logits"] + f[k]["logits_flip"]) / 2) / CFG["temperatures"][k], axis=1)
    pred = s.argmax(1)
    g = group_scores(m["clip_probs"])
    rows = {"y": m["labels"].astype(int), "correct": (pred == m["labels"].astype(int)), "min_side": m["quality"][:, 0], "sharpness": m["quality"][:, 1], "brightness": m["quality"][:, 2],
            "clip_leaf": g["leaf"], "clip_plant": g["plant"]}
    t0 = time.time()
    cols = {k: [] for k in ("overexposed_fraction", "dark_fraction", "contrast", "foreground_fraction", "background_clutter", "n_subjects")}
    for p in m["paths"]:
        with Image.open(str(p)) as im:
            r = measure(im)
        for k in cols:
            cols[k].append(r[k])
    rows.update({k: np.asarray(v) for k, v in cols.items()})
    print(f"{name}: measured {len(m['paths'])} photographs in {time.time() - t0:.0f}s", flush=True)
    return rows


def gap_ci(correct, flag, n=2000):
    idx = rng.integers(0, len(correct), (n, len(correct)))
    c, f = correct[idx].astype(float), flag[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        a1 = (c * f).sum(1) / f.sum(1)
        a0 = (c * ~f).sum(1) / (~f).sum(1)
    d = a0 - a1
    d = d[np.isfinite(d)]
    return [round(float(np.quantile(d, .025)), 4), round(float(np.quantile(d, .975)), 4)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    V, T = table("v3_val_policy"), table("v3_dev_test")
    res, advisory = {}, {}
    for name, direction in SIGNALS:
        v = V[name]
        best = None
        for q in (5, 10, 15, 20, 25, 30) if direction == "lo" else (70, 75, 80, 85, 90, 95):
            thr = float(np.percentile(v, q))
            flag = v < thr if direction == "lo" else v > thr
            if flag.sum() < 20 or (~flag).sum() < 20 or len(np.unique(v)) < 4:
                continue
            gap = V["correct"][~flag].mean() - V["correct"][flag].mean()
            if best is None or gap > best[0]:
                best = (gap, thr, float(flag.mean()))
        if best is None:
            continue
        thr = best[1]
        ft = T[name] < thr if direction == "lo" else T[name] > thr
        if ft.sum() < 20:
            continue
        gap_t = float(T["correct"][~ft].mean() - T["correct"][ft].mean())
        ci = gap_ci(T["correct"], ft)
        key = f"{name}_{direction}"
        res[key] = {"threshold_fitted_on_val_policy": round(thr, 4), "val_policy": {"flagged_share": round(best[2], 3), "accuracy_gap": round(float(best[0]), 4)},
                    "dev_test": {"flagged_share": round(float(ft.mean()), 3), "accuracy_flagged": round(float(T["correct"][ft].mean()), 4), "accuracy_unflagged": round(float(T["correct"][~ft].mean()), 4),
                                 "gap": round(gap_t, 4), "gap_bootstrap_95ci": ci}, "validated": bool(gap_t >= 0.05 and ci[0] > 0)}
        if res[key]["validated"]:
            advisory[key] = {"signal": name, "direction": direction, **{k: res[key][k] for k in ("threshold_fitted_on_val_policy", "dev_test")}}
        print(key, json.dumps(res[key]), flush=True)
    json.dump(res, open(OUT / "quality_validation.json", "w", encoding="utf-8"), indent=1)
    json.dump({"created": time.strftime("%Y-%m-%d"), "provenance": "ml/realworld/v6/quality_validation.py: thresholds fitted on v3_val_policy; 'validated' = accuracy gap >= 5 points on v3_dev_test with a bootstrap 95% CI excluding 0 (development data, not independent)",
               "validated_signals": advisory, "all_candidates": res}, open(ART, "w", encoding="utf-8"), indent=1)
    print("validated:", sorted(advisory))


if __name__ == "__main__":
    main()
