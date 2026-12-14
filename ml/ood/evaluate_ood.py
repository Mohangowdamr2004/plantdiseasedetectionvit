"""
evaluate_ood.py
---------------
Evaluates and fits the image-validation detectors for each classifier from the cached features (ml/ood/extract_features.py).

Data roles (nothing leaks from the test halves into any choice):
  train_sub            fit class means / covariance of the OOD detectors
  val (PlantVillage)   temperature scaling; ID side of every threshold
  OOD "dev" half       choose the OOD METHOD per model (+ shrinkage) by AUROC, and decide the operating point (rule below)
  test (PlantVillage)  + OOD "test" half + field (PlantDoc) + extra    FINAL REPORTING ONLY

Threshold rules (stated here, applied mechanically, never tuned by hand):
  OOD threshold      highest ID retention r in {0.99, 0.98, 0.95, 0.90} of the validation scores such that the pooled false-acceptance
                     rate on the OOD *dev* half is <= 5 %. If none qualifies, r = 0.90 is used and the model is marked `meets_target: false`.
  confidence thresh. the 1st percentile of the temperature-scaled top-1 probability among CORRECTLY classified validation images
                     (i.e. at most 1 % of correct validation predictions are flagged uncertain).
  plant / leaf thresh. same rule as the OOD threshold on the CLIP scores (plant_prob: non-plant dev categories must be rejected, leaf_prob:
                     flowers + non-plant dev categories must be rejected).

    python -m ml.ood.evaluate_ood [--models vit mobilenetv2 cnn vit_legacy] [--write-artifacts]
Writes ml/reports/ood/<model>.json, ml/reports/ood/plant_presence.json and (with --write-artifacts) backend/validation_artifacts/.
"""

import argparse
import csv
import json
import math
from datetime import datetime

import numpy as np
from scipy.special import softmax

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.ood import scores as S
from ml.ood.extract_features import FEATURES, MODELS
from ml.ood.plant_presence import GROUP_SLICES, group_scores

REPORTS = PROJECT_ROOT / "ml" / "reports" / "ood"
ARTIFACTS = PROJECT_ROOT / "backend" / "validation_artifacts"
CATEGORIES = ["flowers", "animals", "humans", "buildings", "ground_soil", "unfamiliar_leaves"]
NON_PLANT = ["animals", "humans", "buildings", "ground_soil"]
RETENTION_TARGETS = (0.99, 0.98, 0.95, 0.90)
MAX_DEV_FAR = 0.05
SHRINKAGES = (1e-3, 1e-2, 1e-1)


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate(k, n):
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def load_npz(model, name):
    d = np.load(FEATURES / model / f"{name}.npz")
    return {k: d[k] for k in d.files}


def ood_meta():
    rows = list(csv.DictReader(open(PROJECT_ROOT / "ml/ood/collection/manifest.csv", encoding="utf-8")))
    return np.array([r["category"] for r in rows]), np.array([r["half"] for r in rows])


def choose_operating_point(id_scores, ood_dev_scores):
    for r in RETENTION_TARGETS:
        th = S.threshold_for_retention(id_scores, r)
        far = S.accept_rate(ood_dev_scores, th)
        if far <= MAX_DEV_FAR:
            return {"retention": r, "threshold": th, "dev_far": far, "meets_target": True}
    r = RETENTION_TARGETS[-1]
    th = S.threshold_for_retention(id_scores, r)
    return {"retention": r, "threshold": th, "dev_far": S.accept_rate(ood_dev_scores, th), "meets_target": False}


def evaluate_model(name, n_classes, write_artifacts):
    D = {s: load_npz(name, s) for s in ("train_sub", "val", "test", "ood", "field", "extra")}
    cat, half = ood_meta()
    dev, tst = half == "dev", half == "test"
    val_l, val_y = D["val"]["logits"], D["val"]["labels"]
    test_l, test_y = D["test"]["logits"], D["test"]["labels"]
    report = {"model": name, "created": datetime.now().isoformat(timespec="seconds"),
              "accuracy": {"val": float((val_l.argmax(1) == val_y).mean()), "test": float((test_l.argmax(1) == test_y).mean())}}

    # ---------------- calibration (temperature scaling on VALIDATION only) ----------------
    T = S.fit_temperature(val_l, val_y)
    cal = {"temperature": T, "fit_on": "validation split (NLL)"}
    for sname, lg, y in (("val", val_l, val_y), ("test", test_l, test_y)):
        for tag, t in (("raw", 1.0), ("calibrated", T)):
            p = softmax(lg / t, axis=1)
            cal[f"{sname}_{tag}"] = {"nll": S.nll(lg, y, t), "ece": S.ece(p.max(1), p.argmax(1) == y), "mean_confidence": float(p.max(1).mean())}
    fl, fy = D["field"]["logits"], D["field"]["labels"]
    m = fy >= 0
    for tag, t in (("raw", 1.0), ("calibrated", T)):
        p = softmax(fl[m] / t, axis=1)
        cal[f"field_{tag}"] = {"n": int(m.sum()), "accuracy": float((p.argmax(1) == fy[m]).mean()), "mean_confidence": float(p.max(1).mean()),
                               "ece": S.ece(p.max(1), p.argmax(1) == fy[m])}
    report["calibration"] = cal

    # ---------------- OOD methods: fitted on train_sub, compared on VAL(ID) vs OOD-dev ----------------
    tr_f, tr_y = D["train_sub"]["features"], D["train_sub"]["labels"]
    detectors = {f"maha@{lam:g}": S.Mahalanobis(lam).fit(tr_f, tr_y, n_classes) for lam in SHRINKAGES}
    detectors["cosine"] = S.CosinePrototype().fit(tr_f, tr_y, n_classes)

    def score(method, set_name):
        d = D[set_name]
        if method == "msp":
            return S.msp(d["logits"])
        if method == "msp_calibrated":
            return softmax(d["logits"] / T, axis=1).max(1)
        if method == "max_logit":
            return S.max_logit(d["logits"])
        if method == "energy":
            return S.energy(d["logits"])
        return detectors[method].score(d["features"])

    methods = ["msp", "msp_calibrated", "max_logit", "energy"] + list(detectors)
    grid = {}
    for meth in methods:
        idv, od = score(meth, "val"), score(meth, "ood")
        grid[meth] = {"dev_auroc": S.auroc(idv, od[dev]),
                      "dev_far_at_95_retention": S.accept_rate(od[dev], S.threshold_for_retention(idv, 0.95)),
                      "dev_far_at_99_retention": S.accept_rate(od[dev], S.threshold_for_retention(idv, 0.99)),
                      "dev_per_category_auroc": {c: S.auroc(idv, od[dev & (cat == c)]) for c in CATEGORIES}}
    best = max(grid, key=lambda k: grid[k]["dev_auroc"])
    report["ood_methods"] = {"selection_rule": "highest AUROC (validation ID vs OOD dev half)", "grid": grid, "selected": best}

    # ---------------- operating point of the selected method; FINAL numbers on the test halves ----------------
    idv, od_all = score(best, "val"), score(best, "ood")
    op = choose_operating_point(idv, od_all[dev])
    th = op["threshold"]
    idt = score(best, "test")
    test_report = {"method": best, "operating_point": op,
                   "auroc_test_id_vs_ood_test": S.auroc(idt, od_all[tst]),
                   "id_test_accepted": rate((idt >= th).sum(), len(idt)),
                   "ood_test_accepted_by_category": {c: rate((od_all[tst & (cat == c)] >= th).sum(), int((tst & (cat == c)).sum())) for c in CATEGORIES},
                   "ood_test_accepted_pooled": rate((od_all[tst] >= th).sum(), int(tst.sum()))}
    # the same for every method at ITS OWN rule-based operating point (shows what the alternatives would have achieved on test)
    alt = {}
    for meth in methods:
        a_idv, a_od, a_idt = score(meth, "val"), score(meth, "ood"), score(meth, "test")
        a_op = choose_operating_point(a_idv, a_od[dev])
        alt[meth] = {"retention": a_op["retention"], "meets_dev_target": a_op["meets_target"],
                     "test_auroc": S.auroc(a_idt, a_od[tst]),
                     "test_id_retained": float((a_idt >= a_op["threshold"]).mean()),
                     "test_ood_far": float((a_od[tst] >= a_op["threshold"]).mean())}
    test_report["all_methods_at_their_own_operating_point"] = alt
    report["ood_final"] = test_report

    # field photographs (supported crops): do detections reject mostly the images the classifier gets wrong?
    sf = score(best, "field")
    sx = score(best, "extra")
    fa = sf >= th
    pred_f = fl.argmax(1)
    fld = {"n_images": int(len(sf)), "accepted": rate(fa.sum(), len(sf)),
           "accuracy_all_mapped": rate((pred_f[m] == fy[m]).sum(), int(m.sum())),
           "accuracy_when_accepted": rate((pred_f[m & fa] == fy[m & fa]).sum(), int((m & fa).sum())),
           "accuracy_when_rejected": rate((pred_f[m & ~fa] == fy[m & ~fa]).sum(), int((m & ~fa).sum())),
           "extra_supported_crop_photos_accepted": rate((sx >= th).sum(), len(sx)),
           "note": "mapped = PlantDoc categories that correspond to a class of this project (cross-dataset labels, class-level matching only)"}
    report["field_photographs"] = fld

    # ---------------- uncertainty (selective prediction) with temperature-scaled confidence ----------------
    pv = softmax(val_l / T, axis=1)
    correct_v = pv.argmax(1) == val_y
    conf_th = float(np.quantile(pv.max(1)[correct_v], 0.01))
    unc = {"rule": "1st percentile of calibrated top-1 probability among correctly classified validation images", "threshold": conf_th, "temperature": T}
    alts = {"msp_raw": softmax(val_l, axis=1).max(1), "msp_calibrated": pv.max(1),
            "margin_calibrated": np.sort(pv, 1)[:, -1] - np.sort(pv, 1)[:, -2], "neg_entropy_calibrated": (pv * np.log(pv + 1e-12)).sum(1)}
    from sklearn.metrics import roc_auc_score
    unc["val_error_detection_auroc"] = {k: float(roc_auc_score(correct_v.astype(int), v)) for k, v in alts.items()} if (~correct_v).any() else None
    for sname, lg, y in (("val", val_l, val_y), ("test", test_l, test_y)):
        p = softmax(lg / T, axis=1)
        ok = p.argmax(1) == y
        kept = p.max(1) >= conf_th
        unc[sname] = {"n": int(len(y)), "kept": rate(kept.sum(), len(y)), "errors_total": int((~ok).sum()), "errors_flagged": int(((~ok) & ~kept).sum()),
                      "correct_flagged": rate(((ok) & ~kept).sum(), int(ok.sum())), "accuracy_kept": float(ok[kept].mean()) if kept.any() else None,
                      "accuracy_all": float(ok.mean())}
    pf = softmax(fl[m] / T, axis=1)
    okf = pf.argmax(1) == fy[m]
    keptf = pf.max(1) >= conf_th
    unc["field"] = {"n": int(m.sum()), "kept": rate(keptf.sum(), int(m.sum())), "accuracy_all": float(okf.mean()),
                    "accuracy_kept": float(okf[keptf].mean()) if keptf.any() else None, "errors_flagged": int(((~okf) & ~keptf).sum()), "errors_total": int((~okf).sum())}
    report["uncertainty"] = unc

    json.dump(report, open(REPORTS / f"{name}.json", "w", encoding="utf-8"), indent=2)
    ckpt = PROJECT_ROOT / MODELS[name][1]
    entry = {"checkpoint": MODELS[name][1], "checkpoint_sha256": file_sha256(ckpt / "model.safetensors" if ckpt.is_dir() else ckpt),
             "method": best, "temperature": T, "thresholds": {"ood": th, "confidence": conf_th},
             "operating_point": {k: op[k] for k in ("retention", "dev_far", "meets_target")}, "artifact": f"{name}.npz" if best.startswith(("maha", "cosine")) else None}
    if write_artifacts and entry["artifact"]:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        np.savez(ARTIFACTS / entry["artifact"], **detectors[best].state())
        entry["shrinkage"] = float(best.split("@")[1]) if best.startswith("maha") else None
    return report, entry


def evaluate_plant_presence():
    cat, half = ood_meta()
    dev, tst = half == "dev", half == "test"
    val = group_scores(np.load(FEATURES / "clip/val.npz")["prompt_probs"])
    test = group_scores(np.load(FEATURES / "clip/test.npz")["prompt_probs"])
    ood = group_scores(np.load(FEATURES / "clip/ood.npz")["prompt_probs"])
    field = group_scores(np.load(FEATURES / "clip/field.npz")["prompt_probs"])
    extra = group_scores(np.load(FEATURES / "clip/extra.npz")["prompt_probs"])
    rep = {"model": "openai/clip-vit-base-patch32 (zero-shot, fixed prompts)"}
    # plant_prob: ID leaves must pass, NON-PLANT dev categories must be rejected
    nonplant_dev = dev & np.isin(cat, NON_PLANT)
    op_p = choose_operating_point(val["plant"], ood["plant"][nonplant_dev])
    # leaf_prob: ID leaves must pass; flowers + non-plant dev categories must be rejected
    notleaf_dev = dev & np.isin(cat, ["flowers"] + NON_PLANT)
    op_l = choose_operating_point(val["leaf"], ood["leaf"][notleaf_dev])
    rep["plant_prob"] = {"operating_point": op_p, "rule": "ID-val retention >= r with dev FAR <= 5% on non-plant categories (animals, humans, buildings, ground_soil)"}
    rep["leaf_prob"] = {"operating_point": op_l, "rule": "ID-val retention >= r with dev FAR <= 5% on flowers + non-plant categories"}
    tp, tl = op_p["threshold"], op_l["threshold"]
    rep["test"] = {
        "plant_prob": {"id_test_pass": rate((test["plant"] >= tp).sum(), len(test["plant"])),
                       "by_category_flagged_non_plant": {c: rate((ood["plant"][tst & (cat == c)] < tp).sum(), int((tst & (cat == c)).sum())) for c in CATEGORIES},
                       "field_pass": rate((field["plant"] >= tp).sum(), len(field["plant"])), "extra_pass": rate((extra["plant"] >= tp).sum(), len(extra["plant"]))},
        "leaf_prob": {"id_test_pass": rate((test["leaf"] >= tl).sum(), len(test["leaf"])),
                      "by_category_leaf_like": {c: rate((ood["leaf"][tst & (cat == c)] >= tl).sum(), int((tst & (cat == c)).sum())) for c in CATEGORIES},
                      "field_leaf_like": rate((field["leaf"] >= tl).sum(), len(field["leaf"]))},
        "auroc_plant_vs_nonplant_test": S.auroc(np.r_[test["plant"]], ood["plant"][tst & np.isin(cat, NON_PLANT)]),
    }
    json.dump(rep, open(REPORTS / "plant_presence.json", "w", encoding="utf-8"), indent=2)
    return {"plant_prob": tp, "leaf_prob": tl}, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--write-artifacts", action="store_true")
    args = ap.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    classes, _ = load_class_mapping()
    config_path = ARTIFACTS / "validation_config.json"
    config = json.load(open(config_path, encoding="utf-8")) if config_path.is_file() else {}
    config.setdefault("models", {})
    if (FEATURES / "clip" / "ood.npz").is_file():
        clip_th, rep = evaluate_plant_presence()
        from huggingface_hub import hf_hub_download
        clip_file = hf_hub_download("openai/clip-vit-base-patch32", "pytorch_model.bin", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
        config["clip"] = {"repo": "openai/clip-vit-base-patch32", "revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
                          "weights_file": "pytorch_model.bin", "weights_sha256": file_sha256(clip_file), "used": "zero-shot, unmodified", "thresholds": clip_th}
        print("plant presence:", json.dumps({k: rep["plant_prob"]["operating_point"][k] for k in ("retention", "dev_far", "meets_target")}),
              "| test non-plant flagged:", {c: v["rate"] for c, v in rep["test"]["plant_prob"]["by_category_flagged_non_plant"].items()})
    for name in args.models:
        rep, entry = evaluate_model(name, len(classes), args.write_artifacts)
        config["models"][name] = entry
        f = rep["ood_final"]
        print(f"[{name}] acc test {rep['accuracy']['test']:.4f} | T={rep['calibration']['temperature']:.3f} | selected {rep['ood_methods']['selected']} "
              f"(dev AUROC {rep['ood_methods']['grid'][rep['ood_methods']['selected']]['dev_auroc']:.4f}) | retention {f['operating_point']['retention']} "
              f"meets={f['operating_point']['meets_target']} | test AUROC {f['auroc_test_id_vs_ood_test']:.4f} | ID kept {f['id_test_accepted']['rate']} "
              f"| OOD pooled FAR {f['ood_test_accepted_pooled']['rate']}")
    config["created"] = datetime.now().isoformat(timespec="seconds")
    if args.write_artifacts:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        json.dump(config, open(config_path, "w", encoding="utf-8"), indent=2)
        print("wrote", config_path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
