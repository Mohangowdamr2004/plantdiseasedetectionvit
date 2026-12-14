"""
quality_study.py
----------------
Derives the image-quality thresholds from CONTROLLED DEGRADATION EXPERIMENTS instead of picking numbers by hand.

Data: 612 stratified images of the PlantVillage VALIDATION split (17 per class; the test split is not used). Each image is degraded
at increasing strength and passed through the three classifiers trained in this project (same preprocessing as the API).
  Resolution experiment   the image is downscaled to s x s (s = 16 ... 224, Lanczos) and then handed to the normal pipeline, which up-samples it
  Blur experiment         Gaussian blur with sigma = 0.5 ... 8 px on the 256 px image
Rules (pre-stated; `TOLERANCE` is a design parameter of the check, shown with the whole curve so it can be judged):
  min_side       the smallest tested side s* such that, for every tested side >= s*, the MEAN accuracy of the three models stays within
                 TOLERANCE (2 percentage points) of its full-resolution value. Images with a shorter side than s* are flagged low-resolution.
  min_sharpness  let sigma* be the smallest blur sigma whose mean accuracy falls more than TOLERANCE below the clean value ("damaging blur").
                 The sharpness threshold is the value of ml/ood/quality.sharpness that maximises Youden's J (TPR on images blurred with sigma >= sigma*
                 minus FPR on clean images) -- i.e. it separates damaging blur from clean validation images as well as this metric can.
Both thresholds are properties of PlantVillage-style images. Sharpness depends on image content (plain background vs clutter), so it can
mis-flag good photographs from other sources; the flag rates on the unrelated and field collections are reported for transparency.

    python -m ml.ood.quality_study [--reuse-accuracy]   (reuse = keep the stored model accuracies, recompute only the sharpness metric / thresholds)
Writes ml/reports/ood/quality_study.json and merges {"quality": {...}} into backend/validation_artifacts/validation_config.json
"""

import csv
import json
import random
from datetime import datetime

import numpy as np
import torch
from PIL import Image, ImageFilter

from ml.common.plantvillage_data import PROJECT_ROOT, load_split
from ml.evaluation.evaluate_model import load_for_eval
from ml.ood.embedding import Blur, Darken, Downscale, Identity, extract, make_transform
from ml.ood.extract_features import MODELS
from ml.ood.quality import brightness, sharpness
from scipy.special import softmax

TOLERANCE = 0.02
SIDES = [16, 24, 32, 48, 64, 96, 128, 160, 192, 224]
SIGMAS = [0.5, 1, 2, 3, 4, 6, 8]
FACTORS = [0.7, 0.5, 0.35, 0.25, 0.15, 0.08]   # darkening factors (brightness multipliers)
REPORT = PROJECT_ROOT / "ml" / "reports" / "ood" / "quality_study.json"
CONFIG = PROJECT_ROOT / "backend" / "validation_artifacts" / "validation_config.json"


def sample_val(per_class=17, seed=7):
    val, _ = load_split("val")
    by = {}
    for s in val:
        by.setdefault(s.label, []).append(s)
    rng = random.Random(seed)
    out = []
    for lab in sorted(by):
        rng.shuffle(by[lab])
        out += by[lab][:per_class]
    return out


def main(reuse=False):
    samples = sample_val()
    paths, labels = [s.path for s in samples], np.array([s.label for s in samples])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    levels = [("clean", 0, Identity())]
    levels += [("side", s, Downscale(s)) for s in SIDES]
    levels += [("blur", sg, Blur(sg)) for sg in SIGMAS]
    levels += [("dark", f, Darken(f)) for f in FACTORS]
    acc = {}
    old = json.load(open(REPORT, encoding="utf-8")) if (reuse and REPORT.is_file()) else None
    if old:   # the degradation accuracies do not depend on the sharpness metric: reuse them, recompute only the metric and thresholds
        for key, a in old["accuracy"].items():
            m_, k_, v_ = key.split("|")
            acc[(m_, k_, float(v_) if k_ != "clean" else 0)] = a
        acc = {(m_, k_, int(v_) if k_ == "side" else (0 if k_ == "clean" else v_)): a for (m_, k_, v_), a in acc.items()}
        acc = {(m_, k_, float(v_)): a for (m_, k_, v_), a in acc.items()}
    for name in ("vit", "mobilenetv2", "cnn"):
        if old and all((name, k, v) in acc for k, v, _ in levels):
            continue
        kind, ckpt = MODELS[name]
        fn, model, info = load_for_eval(kind, PROJECT_ROOT / ckpt, device)
        tf = make_transform(info["image_size"], info["mean"], info["std"])
        for kind_l, val_l, pre in levels:
            if (name, kind_l, val_l) in acc:
                continue
            _, logits = extract(fn, model, paths, tf, device, 32, 4, pre=pre)
            acc[(name, kind_l, val_l)] = float((logits.argmax(1) == labels).mean())
        print(name, "done", flush=True)
        del model, fn
        torch.cuda.empty_cache()

    mean_acc = lambda k, v: float(np.mean([acc[(m, k, v)] for m in ("vit", "mobilenetv2", "cnn")]))  # noqa: E731
    base = mean_acc("clean", 0)
    # ---- resolution rule ----
    ok_side = {s: mean_acc("side", s) >= base - TOLERANCE for s in SIDES}
    min_side = SIDES[-1]
    for s in sorted(SIDES, reverse=True):
        if all(ok_side[t] for t in SIDES if t >= s):
            min_side = s
    # ---- blur rule ----
    damaging = [sg for sg in SIGMAS if mean_acc("blur", sg) < base - TOLERANCE]
    sigma_star = min(damaging) if damaging else None
    clean_sharp = np.array([sharpness(Image.open(p).convert("RGB")) for p in paths])
    blurred = {sg: np.array([sharpness(Image.open(p).convert("RGB").filter(ImageFilter.GaussianBlur(sg))) for p in paths]) for sg in SIGMAS}
    threshold = None
    if sigma_star is not None:
        pos = np.concatenate([blurred[sg] for sg in SIGMAS if sg >= sigma_star])
        cand = np.unique(np.concatenate([clean_sharp, pos]))
        best_j, threshold = -1.0, None
        for t in cand:
            j = (pos < t).mean() - (clean_sharp < t).mean()
            if j > best_j:
                best_j, threshold = j, float(t)
        placement = "maximum Youden J (smallest such value)"
        if best_j >= 1.0 - 1e-12:  # perfect separation: the whole gap between blurred and clean scores works -> take its geometric midpoint
            lo, hi = float(pos[pos < threshold].max()), threshold
            if lo > 0:
                threshold, placement = float(np.sqrt(lo * hi)), "geometric midpoint of the gap between damaging-blur and clean scores (perfect separation)"
        stats = {"youden_j": best_j, "tpr_damaging_blur": float((pos < threshold).mean()), "fpr_clean": float((clean_sharp < threshold).mean()), "placement": placement}
    else:
        stats = {}
    # ---- darkness rule: damaging darkness = largest factor whose mean accuracy falls more than TOLERANCE below clean; threshold separates it from clean images ----
    dark_damaging = [f for f in FACTORS if mean_acc("dark", f) < base - TOLERANCE]
    factor_star = max(dark_damaging) if dark_damaging else None
    clean_bright = np.array([brightness(Image.open(p).convert("RGB")) for p in paths])
    min_brightness = None
    if factor_star is not None:
        pos_b = np.concatenate([np.array([brightness(Darken(f)(Image.open(p).convert("RGB"))) for p in paths]) for f in FACTORS if f <= factor_star])
        best_j, min_brightness = -1.0, None
        for t in np.unique(np.concatenate([clean_bright, pos_b])):
            j = (pos_b < t).mean() - (clean_bright < t).mean()   # flagged = brightness < t
            if j > best_j:
                best_j, min_brightness = j, float(t)
        dark_stats = {"youden_j": best_j, "tpr_damaging_dark": float((pos_b < min_brightness).mean()), "fpr_clean": float((clean_bright < min_brightness).mean())}
    else:
        dark_stats = {}
    # ---- transparency: how often would the thresholds flag the other collections? ----
    def flag_rates(manifest, col="path"):
        rows = list(csv.DictReader(open(PROJECT_ROOT / manifest, encoding="utf-8")))
        out = {}
        for r in rows:
            im = Image.open(PROJECT_ROOT / r[col]).convert("RGB")
            c = r.get("category", "plantdoc_field")
            d = out.setdefault(c, {"n": 0, "low_res": 0, "blurry": 0, "dark": 0})
            d["n"] += 1
            d["low_res"] += int(min(im.size) < min_side)
            d["blurry"] += int(threshold is not None and sharpness(im) < threshold)
            d["dark"] = d.get("dark", 0) + int(min_brightness is not None and brightness(im) < min_brightness)
        return out
    flags = {"unrelated_collection": flag_rates("ml/ood/collection/manifest.csv"), "field_plantdoc": flag_rates("ml/ood/field/manifest.csv")}
    report = {
        "created": datetime.now().isoformat(timespec="seconds"), "n_images": len(paths), "tolerance_pp": TOLERANCE * 100, "baseline_mean_accuracy": base,
        "accuracy": {f"{m}|{k}|{v}": a for (m, k, v), a in acc.items()},
        "mean_accuracy_by_side": {s: mean_acc("side", s) for s in SIDES}, "mean_accuracy_by_blur_sigma": {sg: mean_acc("blur", sg) for sg in SIGMAS},
        "min_side": min_side, "damaging_sigma": sigma_star, "min_sharpness": threshold, "sharpness_stats": stats,
        "mean_accuracy_by_dark_factor": {f: mean_acc("dark", f) for f in FACTORS}, "damaging_dark_factor": factor_star, "min_brightness": min_brightness,
        "brightness_stats": dark_stats, "brightness_clean_percentiles": {str(q): float(np.percentile(clean_bright, q)) for q in (1, 5, 25, 50, 75)},
        "sharpness_clean_percentiles": {str(q): float(np.percentile(clean_sharp, q)) for q in (1, 5, 25, 50, 75)},
        "sharpness_by_sigma_median": {str(sg): float(np.median(v)) for sg, v in blurred.items()},
        "flag_rates_other_collections": flags,
    }
    json.dump(report, open(REPORT, "w", encoding="utf-8"), indent=2)
    cfg = json.load(open(CONFIG, encoding="utf-8")) if CONFIG.is_file() else {}
    cfg["quality"] = {"min_side": min_side, "min_sharpness": threshold, "derived_by": "ml/ood/quality_study.py", "tolerance_pp": TOLERANCE * 100}
    # the brightness threshold is kept apart: it is used by the image-aware analysis pipeline (backend/analysis_config.json), not by the earlier /predict validation
    cfg["quality_dark"] = {"min_brightness": min_brightness, "damaging_factor": factor_star}
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(CONFIG, "w", encoding="utf-8"), indent=2)
    print("baseline", round(base, 4), "| min_side", min_side, "| damaging sigma", sigma_star, "| min_sharpness", threshold, stats)
    print("accuracy by side", {s: round(mean_acc("side", s), 3) for s in SIDES})
    print("accuracy by blur", {sg: round(mean_acc("blur", sg), 3) for sg in SIGMAS})


if __name__ == "__main__":
    import sys
    main(reuse="--reuse-accuracy" in sys.argv)
