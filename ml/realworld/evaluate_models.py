"""
evaluate_models.py  (Phase 7, items 1-6 and 11)
-----------------------------------------------
Evaluates single classifiers from the CACHED features (ml/realworld/features) on IDENTICAL test images:
  * PlantVillage held-out test split (laboratory), real-world independent test set (rw_test)
  * accuracy with Wilson 95 % CI, macro precision / recall / F1 (over classes present in the test set), per-crop and per-class accuracy, per-dataset accuracy,
    crop-level accuracy, confusion matrix (CSV), calibration (temperature fitted on rw_val_policy ONLY; ECE / NLL on rw_test)
  * ablations chosen on rw_val_policy: horizontal-flip test-time augmentation, crop-restricted decoding (predict the crop, then the best class of that crop)

    python -m ml.realworld.evaluate_models --models vit_v1 mobilenetv2_v1 cnn_v1 --tag v1
"""
import argparse
import csv
import json

import numpy as np
from scipy.special import softmax

from ml.common.labels import crop_of
from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.realworld import metrics as M
from ml.realworld.sets import FEATURES

REPORTS = PROJECT_ROOT / "ml" / "reports" / "realworld"
CLASSES, _ = load_class_mapping()
CROPS = sorted({crop_of(c) for c in CLASSES})
CLS_CROP = np.array([CROPS.index(crop_of(c)) for c in CLASSES])
NC = len(CLASSES)


def feats(set_name, mid):
    d = np.load(FEATURES / f"{set_name}__{mid}.npz")
    return {k: d[k] for k in d.files}


def meta(set_name):
    d = np.load(FEATURES / f"{set_name}.npz", allow_pickle=True)
    return {k: d[k] for k in d.files}


def view_logits(d, view):
    return (d["logits"] + d["logits_flip"]) / 2 if view == "tta_flip" else d["logits"]


def crop_probs(p):
    out = np.zeros((len(p), len(CROPS)))
    for c in range(NC):
        out[:, CLS_CROP[c]] += p[:, c]
    return out


def decode(p, mode):
    """mode 'flat': argmax over classes; 'crop_first': pick the crop with the largest summed probability, then the best class WITHIN that crop."""
    if mode == "flat":
        return p.argmax(1)
    cr = crop_probs(p).argmax(1)
    mask = CLS_CROP[None, :] == cr[:, None]
    return np.where(mask, p, -1).argmax(1)


def summarize(y, pred, conf=None, ds=None):
    n = len(y)
    out = {"n_images": n, "accuracy": M.rate((pred == y).sum(), n)}
    pr = M.prf(y, pred, NC)
    out["macro_precision"], out["macro_recall"], out["macro_f1"] = pr["macro_precision"], pr["macro_recall"], pr["macro_f1"]
    out["n_classes_present"] = pr["n_classes_present"]
    out["crop_level_accuracy"] = M.rate((CLS_CROP[pred] == CLS_CROP[y]).sum(), n)
    pc = {}
    for c in range(NC):
        m = y == c
        if m.any():
            pc[CLASSES[c]] = {"n": int(m.sum()), "accuracy": M.rate((pred[m] == c).sum(), int(m.sum())), "precision": float(pr["per_class"]["precision"][c]),
                              "recall": float(pr["per_class"]["recall"][c]), "f1": float(pr["per_class"]["f1"][c])}
    out["per_class"] = pc
    out["per_crop"] = {}
    for ci, crop in enumerate(CROPS):
        m = CLS_CROP[y] == ci
        if m.any():
            out["per_crop"][crop] = {"n": int(m.sum()), "disease_level_accuracy": M.rate((pred[m] == y[m]).sum(), int(m.sum())),
                                     "crop_recognised": M.rate((CLS_CROP[pred[m]] == ci).sum(), int(m.sum()))}
    if ds is not None:
        out["per_dataset"] = {}
        for d in sorted(set(ds)):
            m = ds == d
            out["per_dataset"][d] = {"n": int(m.sum()), "accuracy": M.rate((pred[m] == y[m]).sum(), int(m.sum()))}
    if conf is not None:
        out["calibration"] = {"ece": M.ece(conf, (pred == y).astype(float)), "mean_confidence": float(conf.mean()), "accuracy": float((pred == y).mean())}
    return out, pr["cm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    rep = {"tag": args.tag, "test_set": "rw_test (independent real-world test photographs, ml/realworld/data/splits.csv)", "models": {}}
    mt, mv = meta("rw_test"), meta("rw_val_policy")
    yt, yv, ds = mt["labels"].astype(int), mv["labels"].astype(int), mt["dataset"]
    for mid in args.models:
        ft, fv = feats("rw_test", mid), feats("rw_val_policy", mid)
        res = {}
        # ---- choose view / decoding on rw_val_policy (never on the test set)
        scores = {}
        for view in ("full", "tta_flip"):
            for mode in ("flat", "crop_first"):
                p = softmax(view_logits(fv, view), 1)
                scores[f"{view}|{mode}"] = float((decode(p, mode) == yv).mean())
        best = max(scores, key=lambda k: (scores[k], k.startswith("full"), k.endswith("flat")))
        view, mode = best.split("|")
        T = M.fit_temperature(view_logits(fv, view), yv)
        res["selection_on_val_policy"] = {"val_policy_accuracy_by_option": scores, "chosen_view": view, "chosen_decoding": mode, "temperature": T, "n_val_policy": int(len(yv))}
        # baseline option (plain full image, flat) always reported as well
        for label, (vw, md) in {"default (full image, flat)": ("full", "flat"), f"chosen ({view}, {mode})": (view, mode)}.items():
            lg = view_logits(ft, vw)
            p_raw = softmax(lg, 1)
            p_cal = softmax(lg / T, 1) if (vw, md) == (view, mode) else softmax(lg / M.fit_temperature(view_logits(fv, vw), yv), 1)
            pred = decode(p_cal, md)
            conf = p_cal[np.arange(len(pred)), pred]
            s, cm = summarize(yt, pred, conf, ds)
            s["calibration"]["ece_uncalibrated"] = M.ece(p_raw.max(1), (p_raw.argmax(1) == yt).astype(float))
            s["calibration"]["nll_calibrated"] = M.nll(lg, yt, T)
            s["calibration"]["nll_uncalibrated"] = M.nll(lg, yt, 1.0)
            s["calibration"]["reliability_bins"] = M.reliability_bins(conf, (pred == yt).astype(float))
            res[label] = s
            if label.startswith("chosen"):
                with open(REPORTS / f"confusion_{args.tag}_{mid}.csv", "w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["true\\pred"] + CLASSES)
                    for i, row in enumerate(cm):
                        w.writerow([CLASSES[i]] + list(map(int, row)))
        # ---- laboratory test split
        pv = feats("pv_test", mid)
        pvm = meta("pv_test")
        pvp = pv["logits"].argmax(1)
        res["plantvillage_test"] = {"n_images": int(len(pvp)), "accuracy": M.rate((pvp == pvm["labels"].astype(int)).sum(), len(pvp)),
                                    "macro_f1": M.prf(pvm["labels"].astype(int), pvp, NC)["macro_f1"]}
        rep["models"][mid] = res
        a = res[f"chosen ({view}, {mode})"]
        print(f"{mid:20s} rw_test acc {100 * a['accuracy']['rate']:.1f}% (CI {100 * a['accuracy']['ci95'][0]:.1f}-{100 * a['accuracy']['ci95'][1]:.1f}) macroF1 {100 * a['macro_f1']:.1f}% | "
              f"default {100 * res['default (full image, flat)']['accuracy']['rate']:.1f}% | PV test {100 * res['plantvillage_test']['accuracy']['rate']:.2f}% | view {view}/{mode} T={T:.2f}")
    (REPORTS / f"model_eval_{args.tag}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
