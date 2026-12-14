"""
make_validation_report.py -- renders docs/VALIDATION_RESULTS.md from the machine-written JSON reports in ml/reports/ood/ only.
No number in the document is typed by hand.   python -m ml.ood.make_validation_report
"""

import json
from datetime import datetime

from ml.common.plantvillage_data import PROJECT_ROOT

R = PROJECT_ROOT / "ml" / "reports" / "ood"
OUT = PROJECT_ROOT / "docs" / "VALIDATION_RESULTS.md"
MODELS = [("vit", "ViT-B/16"), ("mobilenetv2", "MobileNetV2"), ("cnn", "Custom CNN"), ("vit_legacy", "Legacy ViT (third-party reference)")]
CATS = ["flowers", "animals", "humans", "buildings", "ground_soil", "unfamiliar_leaves"]


def load(name):
    p = R / name
    return json.load(open(p, encoding="utf-8")) if p.is_file() else None


def pct(r, d=1):
    return "n/a" if r is None else f"{100 * r:.{d}f}%"


def rr(x, d=1):
    """{'k','n','rate','ci95'} -> '3.2% (3/94; 95% CI 1.1–9.0%)'"""
    if not x or x.get("rate") is None:
        return "n/a"
    lo, hi = x["ci95"]
    return f"{100 * x['rate']:.{d}f}% ({x['k']}/{x['n']}; CI {100 * lo:.1f}–{100 * hi:.1f}%)"


def main():
    L = ["# Image validation and out-of-distribution (OOD) handling — measured results (auto-generated)", "",
         f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m ml.ood.make_validation_report` from `ml/reports/ood/*.json`. Re-run the evaluation scripts instead of editing by hand._", ""]
    coll = json.load(open(PROJECT_ROOT / "ml/ood/collection/summary.json", encoding="utf-8")) if (PROJECT_ROOT / "ml/ood/collection/summary.json").is_file() else None
    if coll:
        L += ["## 1. Evaluation collections", "",
              "All collections are **separate from PlantVillage** and were never used for training any classifier. Every unrelated image has a deterministic **dev** or **test** half (hash of its path): "
              "the dev half was used only to choose methods / operating points, the test half only for the numbers in §5. Sources, licenses and image indices are in `ml/ood/collection/manifest.csv`.", "",
              "| Category | Source | Dev | Test |", "|---|---|---|---|"]
        src = {"flowers": "Oxford Flowers-102 (`nkirschi/oxford-flowers`)", "animals": "Oxford-IIIT Pets (`enterprise-explorers/oxford-pets`) — cats, dogs",
               "humans": "CelebA face portraits (`huggan/CelebA-faces-with-attributes`) — **faces only**", "buildings": "Europe landmarks (`SablikJan/europe-landmarks-classification`)",
               "ground_soil": "Natural ground textures (`texturedesign/td01_natural-ground-textures`), 512 px crops — soil/gravel/sand, not necessarily agricultural soil",
               "unfamiliar_leaves": "Leaves of crops outside the 14 supported: blackgram and Aegle marmelos / hog plum / lemon (`Project-AgML/*`, cc-by-4.0)"}
        for c in CATS:
            L.append(f"| {c} | {src[c]} | {coll['counts'][c]['dev']} | {coll['counts'][c]['test']} |")
        L += ["", f"Plus **{coll['field_images']} in-the-wild photographs of supported crops** (PlantDoc test split, `agyaatcoder/PlantDoc`, cc-by-4.0) used only as a field-photo probe, and the 4 non-PlantVillage photographs of supported crops found inside `MP_dataset/`.", ""]

    pp = load("plant_presence.json")
    if pp:
        o, t = pp["plant_prob"]["operating_point"], pp["test"]
        L += ["## 2. Plant presence (pretrained zero-shot CLIP ViT-B/32)", "",
              "OpenAI CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, revision `3d74acf9…`), used **zero-shot** with fixed prompts written before any result was seen (`ml/ood/plant_presence.py`). It was not trained or modified here. "
              "Limitations: prompt-dependent, biased by web data, can be fooled, says nothing about *which* crop.", "",
              f"* `plant_prob` threshold = {o['threshold']:.4f} — rule: highest validation retention (99/98/95/90 %) with ≤ 5 % false acceptance on the *dev* half of animals/humans/buildings/ground. Selected retention **{o['retention']:.0%}** (dev FAR {pct(o['dev_far'])}; meets target: {o['meets_target']}).",
              f"* PlantVillage test images passing the plant check: {rr(t['plant_prob']['id_test_pass'])}.", "",
              "| Unrelated category (test half) | flagged NON-PLANT | looks leaf-like |", "|---|---|---|"]
        for c in CATS:
            L.append(f"| {c} | {rr(t['plant_prob']['by_category_flagged_non_plant'][c])} | {rr(t['leaf_prob']['by_category_leaf_like'][c])} |")
        L += ["", f"Field photographs (supported crops) passing the plant check: {rr(t['plant_prob']['field_pass'])}; judged leaf-like: {rr(t['leaf_prob']['field_leaf_like'])}. AUROC plant vs non-plant (test): {t['auroc_plant_vs_nonplant_test']:.4f}.", ""]

    L += ["## 3. Calibration (temperature scaling fitted on the validation split)", "",
          "| Model | T | test ECE raw → calibrated | test NLL raw → calibrated | field-photo accuracy | field mean confidence raw / calibrated |", "|---|---|---|---|---|---|"]
    for key, label in MODELS:
        r = load(f"{key}.json")
        if not r:
            continue
        c = r["calibration"]
        L.append(f"| {label} | {c['temperature']:.3f} | {c['test_raw']['ece']:.4f} → {c['test_calibrated']['ece']:.4f} | {c['test_raw']['nll']:.4f} → {c['test_calibrated']['nll']:.4f} | "
                 f"{pct(c['field_raw']['accuracy'])} (n={c['field_raw']['n']}) | {c['field_raw']['mean_confidence']:.2f} / {c['field_calibrated']['mean_confidence']:.2f} |")
    L += ["", "Calibration fixes the in-distribution scores (ECE falls to ≈0) but **does not transfer to photographs that look different**: on field photographs the calibrated mean confidence stays far above the actual accuracy. A calibrated probability is still not an OOD detector.", ""]

    L += ["## 4. OOD method selection (development half) and final operating point", "",
          "Methods: softmax confidence (MSP, the baseline), max-logit, energy, **Mahalanobis distance** in the classifier's embedding (shrinkage ∈ {0.001, 0.01, 0.1}), **class-prototype cosine similarity**. "
          "Selection rule: highest AUROC of validation-ID vs OOD-dev. Operating point rule: highest ID retention in {99, 98, 95, 90 %} such that pooled dev false acceptance ≤ 5 %.", "",
          "| Model | selected | dev AUROC | retention | test AUROC (ID test vs OOD test) | PlantVillage test kept | unrelated test accepted |", "|---|---|---|---|---|---|---|"]
    for key, label in MODELS:
        r = load(f"{key}.json")
        if not r:
            continue
        g, f = r["ood_methods"], r["ood_final"]
        L.append(f"| {label} | {g['selected']} | {g['grid'][g['selected']]['dev_auroc']:.4f} | {f['operating_point']['retention']:.0%} (meets: {f['operating_point']['meets_target']}) | "
                 f"{f['auroc_test_id_vs_ood_test']:.4f} | {rr(f['id_test_accepted'])} | {rr(f['ood_test_accepted_pooled'])} |")
    L += ["", "Every method at its own rule-based operating point (test half) — shows why softmax confidence alone is not enough:", "",
          "| Model | method | retention | meets dev target | test AUROC | PlantVillage test kept | unrelated test accepted (FAR) |", "|---|---|---|---|---|---|---|"]
    for key, label in MODELS:
        r = load(f"{key}.json")
        if not r:
            continue
        for meth, v in r["ood_final"]["all_methods_at_their_own_operating_point"].items():
            L.append(f"| {label} | {meth} | {v['retention']:.0%} | {v['meets_dev_target']} | {v['test_auroc']:.4f} | {pct(v['test_id_retained'])} | {pct(v['test_ood_far'])} |")
    L.append("")

    q = load("quality_study.json")
    if q:
        L += ["## 5. Quality thresholds (controlled degradation experiments, validation images)", "",
              f"{q['n_images']} validation images; baseline mean accuracy of the three classifiers {pct(q['baseline_mean_accuracy'])}; tolerance {q['tolerance_pp']:.0f} percentage points.", "",
              "| Down-scaled to (px) | " + " | ".join(str(s) for s in q["mean_accuracy_by_side"]) + " |", "|---|" + "---|" * len(q["mean_accuracy_by_side"]),
              "| mean accuracy | " + " | ".join(pct(v) for v in q["mean_accuracy_by_side"].values()) + " |", "",
              "| Gaussian blur σ (px) | " + " | ".join(str(s) for s in q["mean_accuracy_by_blur_sigma"]) + " |", "|---|" + "---|" * len(q["mean_accuracy_by_blur_sigma"]),
              "| mean accuracy | " + " | ".join(pct(v) for v in q["mean_accuracy_by_blur_sigma"].values()) + " |", "",
              f"**Derived thresholds:** minimum shorter side = **{q['min_side']} px** (smallest tested side from which accuracy stays within tolerance); damaging blur starts at σ = **{q['damaging_sigma']}**; "
              f"minimum sharpness = **{q['min_sharpness']:.2f}** (Youden-optimal separation of damaging blur from clean images: TPR {pct(q['sharpness_stats'].get('tpr_damaging_blur'))}, FPR on clean {pct(q['sharpness_stats'].get('fpr_clean'))}).", "",
              "How often these thresholds would flag the other collections (transparency — sharpness depends on content, so it can mis-flag good photographs from other sources):", "",
              "| Collection | n | low resolution | blurry |", "|---|---|---|---|"]
        for coll_name, cats in q["flag_rates_other_collections"].items():
            for c, d in cats.items():
                L.append(f"| {c} | {d['n']} | {pct(d['low_res'] / d['n'])} | {pct(d['blurry'] / d['n'])} |")
        L.append("")

    L += ["## 6. End-to-end pipeline (the exact `decide` rules of the backend) — test halves only", "",
          "False rejection = a supported PlantVillage test leaf that does not end in an accepted state. False acceptance = an unrelated image that **does** end in an accepted state (a confirmed diagnosis would be shown). "
          "UNCERTAIN_PREDICTION counts as not accepted. Intervals: Wilson 95 %.", "",
          "| Model | false rejection (supported leaves, PlantVillage test) | false acceptance (all unrelated) | false acceptance (non-leaf categories only) | field photos accepted |", "|---|---|---|---|---|"]
    for key, label in MODELS:
        r = load(f"pipeline_{key}.json")
        if not r:
            continue
        L.append(f"| {label} | {rr(r['supported_leaves_test']['false_rejection'])} | {rr(r['unrelated_test_half']['pooled_false_acceptance'])} | {rr(r['unrelated_test_half']['non_leaf_only_false_acceptance'])} | {rr(r['field_photographs']['accepted'])} |")
    L += ["", "### False acceptance by category (unrelated test half)", "", "| Model | " + " | ".join(CATS) + " |", "|---|" + "---|" * len(CATS)]
    for key, label in MODELS:
        r = load(f"pipeline_{key}.json")
        if r:
            L.append(f"| {label} | " + " | ".join(f"{r['unrelated_test_half']['by_category'][c]['false_acceptance']['k']}/{r['unrelated_test_half']['by_category'][c]['n']}" for c in CATS) + " |")
    L += ["", "### How the unrelated test images were classified (state counts)", ""]
    for key, label in MODELS:
        r = load(f"pipeline_{key}.json")
        if not r:
            continue
        L += [f"**{label}**", "", "| Category | " + " | ".join(["NON_PLANT_IMAGE", "OUT_OF_DISTRIBUTION", "UNSUPPORTED_CROP", "LOW_QUALITY_IMAGE", "UNCERTAIN_PREDICTION", "accepted (SUPPORTED/HEALTHY)"]) + " |", "|---|" + "---|" * 6]
        for c in CATS:
            sc = r["unrelated_test_half"]["by_category"][c]["state_counts"]
            acc = sc.get("SUPPORTED_PREDICTION", 0) + sc.get("HEALTHY_PREDICTION", 0)
            L.append(f"| {c} | " + " | ".join(str(sc.get(s, 0)) for s in ["NON_PLANT_IMAGE", "OUT_OF_DISTRIBUTION", "UNSUPPORTED_CROP", "LOW_QUALITY_IMAGE", "UNCERTAIN_PREDICTION"]) + f" | {acc} |")
        L.append("")
    L += ["### Supported leaves: states and accuracy", "", "| Model | PlantVillage test states | accuracy (all) | accuracy (accepted only) | false rejection healthy classes | false rejection diseased classes |", "|---|---|---|---|---|---|"]
    for key, label in MODELS:
        r = load(f"pipeline_{key}.json")
        if r:
            s = r["supported_leaves_test"]
            L.append(f"| {label} | {', '.join(f'{k} {v}' for k, v in s['state_counts'].items())} | {pct(s['accuracy_all'], 2)} | {pct(s['accuracy_when_accepted'], 2)} | "
                     f"{rr(s['healthy_true_classes']['false_rejection'])} | {rr(s['diseased_true_classes']['false_rejection'])} |")
    L += ["", "### In-the-wild photographs of supported crops (PlantDoc) — what the validation does with them", "",
          "| Model | accepted | classifier accuracy, all mapped (cross-dataset class matching) | accuracy when accepted | accuracy when not accepted |", "|---|---|---|---|---|"]
    for key, label in MODELS:
        r = load(f"pipeline_{key}.json")
        if r:
            f = r["field_photographs"]
            L.append(f"| {label} | {rr(f['accepted'])} | {rr(f['accuracy_all_mapped'])} | {rr(f['accuracy_when_accepted'])} | {rr(f['accuracy_when_not_accepted'])} |")
    L += ["", "These are real-world photographs of crops the system supports. Most are **not** accepted, and the classifiers' accuracy on them is far below the PlantVillage figures: PlantVillage-trained models do not generalise to field photographs, and the validation correctly declines most of them. The price is a high rejection rate for genuine field photos.", ""]
    for key, label in MODELS[:3]:
        r = load(f"pipeline_{key}.json")
        if r and r.get("degraded_supported_leaves"):
            L += [f"### Degraded supported leaves — {label}", "", "| degradation | n | LOW_QUALITY_IMAGE | still accepted as a diagnosis |", "|---|---|---|---|"]
            for k, v in r["degraded_supported_leaves"].items():
                L.append(f"| {k} | {v['n']} | {rr(v['low_quality'])} | {rr(v['still_accepted_as_diagnosis'])} |")
            L.append("")

    L += ["## 7. Uncertainty (temperature-scaled confidence) — is the decision rule useful?", "",
          "Threshold rule: 1st percentile of the calibrated top-1 probability among *correctly classified validation images*. Error-detection AUROC compares possible scores on the validation split.", "",
          "| Model | threshold | test images kept | test errors flagged | accuracy kept vs all (test) | field: accuracy kept vs all | error-detection AUROC (val): MSP raw / calibrated / margin |", "|---|---|---|---|---|---|---|"]
    for key, label in MODELS:
        r = load(f"{key}.json")
        if not r:
            continue
        u = r["uncertainty"]
        a = u["val_error_detection_auroc"] or {}
        fk = u["field"]
        L.append(f"| {label} | {u['threshold']:.3f} | {rr(u['test']['kept'])} | {u['test']['errors_flagged']}/{u['test']['errors_total']} | {pct(u['test']['accuracy_kept'], 2)} vs {pct(u['test']['accuracy_all'], 2)} | "
                 f"{pct(fk['accuracy_kept'])} vs {pct(fk['accuracy_all'])} | {a.get('msp_raw', float('nan')):.3f} / {a.get('msp_calibrated', float('nan')):.3f} / {a.get('margin_calibrated', float('nan')):.3f} |")
    L.append("")
    OUT.write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
