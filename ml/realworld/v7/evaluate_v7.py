"""
evaluate_v7.py -- V7 per-model / per-class / per-photograph-source evaluation on CACHED outputs (no training, no GPU).

For ViT-B/16 v3, MobileNetV2 v3 and the served fusion (0.7 / 0.3, flip view, same temperatures): accuracy with Wilson CI, macro precision / recall / F1, per-class precision / recall /
F1 / support, 36x36 confusion matrices, ECE, agreement analysis (accuracy when the two models agree vs disagree), per-source accuracy (which photograph collection the images come from)
and per-crop reliability.  Development data only: v3_dev_test (n = 2,263) -- NOT independent, the sealed set is never read.
Writes ml/reports/v7/eval/{summary.json, per_class_<model>.csv, confusion_<model>.csv}.
    python -m ml.realworld.v7.evaluate_v7
"""
import csv
import json
import math

import numpy as np
from scipy.special import log_softmax, softmax

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.evaluate_models import CLASSES, CLS_CROP, CROPS, NC
from ml.realworld.v6.posthoc import CFG, MNV, TEMP, VIT, ece, load
from ml.realworld.v7.analyze_tta import load_served, served_views

OUT = PROJECT_ROOT / "ml" / "reports" / "v7" / "eval"
W, TAU = CFG["fusion"]["weights"], CFG["fusion"]["tau"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 4), round(min(1, c + h), 4)]


def prf(y, pred):
    cm = np.zeros((NC, NC), int)
    np.add.at(cm, (y, pred), 1)
    tp, sup, pr = np.diag(cm), cm.sum(1), cm.sum(0)
    p = np.divide(tp, pr, out=np.zeros(NC), where=pr > 0)
    r = np.divide(tp, sup, out=np.zeros(NC), where=sup > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(NC), where=(p + r) > 0)
    return cm, p, r, f, sup


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = load("v3_dev_test")
    y, src = D["y"], D["src"]
    lv, lm = log_softmax(D[VIT] / TEMP[VIT], 1), log_softmax(D[MNV] / TEMP[MNV], 1)
    probs = {"vit": softmax(lv, 1), "mnv2": softmax(lm, 1), "fusion": softmax(W[VIT] * lv + W[MNV] * lm, 1)}
    if served_views():      # V7: the served fusion also averages centre-crop views; the V6 full + flip fusion is kept as a comparison row
        _, z = load_served("v3_dev_test")
        zv, zm = log_softmax(z[VIT] / TEMP[VIT], 1), log_softmax(z[MNV] / TEMP[MNV], 1)
        probs = {"vit": probs["vit"], "mnv2": probs["mnv2"], "fusion": softmax(W[VIT] * zv + W[MNV] * zm, 1), "fusion_v6views": probs["fusion"]}
    res = {"set": "v3_dev_test (development, NOT independent), n=%d, classes present=%d of 36" % (len(y), len(set(y.tolist()))), "tau_fusion": TAU, "models": {}}
    n = len(y)
    for k, P in probs.items():
        pred, conf = P.argmax(1), P.max(1)
        ok = pred == y
        cm, p, r, f, sup = prf(y, pred)
        present = sup > 0
        m = {"accuracy": round(float(ok.mean()), 4), "accuracy_ci95": wilson(int(ok.sum()), n), "macro_precision": round(float(p[present].mean()), 4),
             "macro_recall": round(float(r[present].mean()), 4), "macro_f1": round(float(f[present].mean()), 4),
             "crop_level_accuracy": round(float((CLS_CROP[pred] == CLS_CROP[y]).mean()), 4), "ece": round(ece(conf, ok.astype(float)), 4),
             "top3_accuracy": round(float(np.mean([y[i] in np.argsort(-P[i])[:3] for i in range(n)])), 4)}
        m["per_source_accuracy"] = {s: {"n": int((src == s).sum()), "accuracy": round(float(ok[src == s].mean()), 4)} for s in sorted(set(src.tolist())) if (src == s).sum() >= 20}
        pc = {}
        for c in sorted(set(CLS_CROP.tolist())):
            sel = CLS_CROP[pred] == c
            if sel.sum() >= 10:
                pc[CROPS[c]] = {"n_predicted": int(sel.sum()), "accuracy_of_predictions": round(float(ok[sel].mean()), 4), "ece": round(ece(conf[sel], ok[sel].astype(float)), 4)}
        m["per_predicted_crop"] = pc
        res["models"][k] = m
        with open(OUT / f"per_class_{k}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["class", "support", "precision", "recall", "f1"])
            for i in range(NC):
                w.writerow([CLASSES[i], int(sup[i]), round(float(p[i]), 4), round(float(r[i]), 4), round(float(f[i]), 4)])
        with open(OUT / f"confusion_{k}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["true\\pred"] + CLASSES)
            for i in range(NC):
                w.writerow([CLASSES[i]] + cm[i].tolist())
        off = [(int(cm[i, j]), CLASSES[i], CLASSES[j]) for i in range(NC) for j in range(NC) if i != j and cm[i, j] > 0]
        res["models"][k]["largest_confusions"] = [{"n": a, "true": b, "predicted": c} for a, b, c in sorted(off, reverse=True)[:10]]
    # ---- domain view: photographs from collections the models were / were NOT trained on (see ml/realworld/data_v3 partition) ----
    GROUPS = {"same_collections_held_out_images": ["plantwild", "plantseg", "plantdoc_train", "plantdoc_extended"],
              "new_collections_all": ["digigreen", "plantdoc_test", "plantpathology2021"],
              "new_collections_excluding_plantpathology2021 (digigreen + PlantDoc official test)": ["digigreen", "plantdoc_test"]}
    res["domain_groups"] = {}
    for gname, srcs in GROUPS.items():
        g = np.isin(src, srcs)
        row = {"n": int(g.sum()), "sources": srcs, "classes_present": int(len(set(y[g].tolist())))}
        for k, P in probs.items():
            pred, conf = P.argmax(1), P.max(1)
            okk = (pred == y)[g]
            cm_, p_, r_, f_, sup_ = prf(y[g], pred[g])
            row[k] = {"accuracy": round(float(okk.mean()), 4), "ci95": wilson(int(okk.sum()), int(g.sum())), "macro_f1": round(float(f_[sup_ > 0].mean()), 4)}
        cfg_ = probs["fusion"].max(1)[g] >= TAU
        okf = (probs["fusion"].argmax(1) == y)[g]
        row["fusion_confident_ge_tau_before_gates"] = {"share": round(float(cfg_.mean()), 4), "accuracy": round(float(okf[cfg_].mean()), 4) if cfg_.any() else None, "n": int(cfg_.sum())}
        tv = CFG["v3_policy"]["tau"]
        cv_ = (probs["vit"].max(1) >= tv)[g]
        okv_ = (probs["vit"].argmax(1) == y)[g]
        row["vit_alone_confident_ge_its_tau_before_gates"] = {"tau": tv, "share": round(float(cv_.mean()), 4), "accuracy": round(float(okv_[cv_].mean()), 4) if cv_.any() else None, "n": int(cv_.sum())}
        rng_ = np.random.default_rng(20261117)
        c_v, c_f = (probs["vit"].argmax(1) == y)[g].astype(float), (probs["fusion"].argmax(1) == y)[g].astype(float)
        ii = rng_.integers(0, len(c_v), (3000, len(c_v)))
        dd = (c_f[ii] - c_v[ii]).mean(1)
        row["fusion_minus_vit"] = {"delta": round(float(c_f.mean() - c_v.mean()), 4), "paired_bootstrap_ci95": [round(float(np.quantile(dd, .025)), 4), round(float(np.quantile(dd, .975)), 4)]}
        # informational ONLY (not a selection: dev_test must not be used to choose weights): ViT weight sweep of the same log-linear fusion
        row["info_vit_weight_sweep_accuracy"] = {str(w_): round(float((softmax(w_ * lv + (1 - w_) * lm, 1).argmax(1) == y)[g].mean()), 4) for w_ in (1.0, 0.85, 0.7, 0.5)}
        res["domain_groups"][gname] = row
    # the largest single confusion: where do those photographs come from?
    pf_ = probs["fusion"].argmax(1)
    top = res["models"]["fusion"]["largest_confusions"][0]
    ti, tj = CLASSES.index(top["true"]), CLASSES.index(top["predicted"])
    mm = (y == ti) & (pf_ == tj)
    res["largest_confusion_by_source"] = {"true": top["true"], "predicted": top["predicted"], "n": int(mm.sum()), "support_of_true_class": int((y == ti).sum()),
                                          "by_source_errors_over_support": {sname: [int((mm & (src == sname)).sum()), int(((y == ti) & (src == sname)).sum())] for sname in sorted(set(src.tolist())) if ((y == ti) & (src == sname)).any()},
                                          "mean_fused_confidence_of_these_errors": round(float(probs["fusion"].max(1)[mm].mean()), 4), "share_reaching_tau": round(float((probs["fusion"].max(1)[mm] >= TAU).mean()), 4),
                                          "share_of_total_accuracy_points": round(float(mm.sum() / n), 4)}
    # does fusion help?  agreement analysis + weakest classes
    pv, pm, pf = (probs[k].argmax(1) for k in ("vit", "mnv2", "fusion"))
    agree = pv == pm
    res["agreement"] = {"models_agree_share": round(float(agree.mean()), 4), "accuracy_when_agree": round(float((pf[agree] == y[agree]).mean()), 4),
                        "accuracy_when_disagree_fusion": round(float((pf[~agree] == y[~agree]).mean()), 4),
                        "accuracy_when_disagree_vit": round(float((pv[~agree] == y[~agree]).mean()), 4), "accuracy_when_disagree_mnv2": round(float((pm[~agree] == y[~agree]).mean()), 4),
                        "oracle_either_model_correct": round(float(((pv == y) | (pm == y)).mean()), 4)}
    cf = probs["fusion"].max(1)
    sel = cf >= TAU
    res["fusion_confidence_ge_tau_before_gates"] = {"share": round(float(sel.mean()), 4), "accuracy": round(float((pf[sel] == y[sel]).mean()), 4)}
    _, _, rv, _, sup = prf(y, pv)
    _, _, rf, _, _ = prf(y, pf)
    _, _, rm, _, _ = prf(y, pm)
    res["per_class_recall_fusion_minus_vit"] = {CLASSES[i]: {"support": int(sup[i]), "delta": round(float(rf[i] - rv[i]), 3)} for i in range(NC) if sup[i] >= 20 and abs(rf[i] - rv[i]) >= 0.05}
    res["weakest_classes_fusion_recall_support_ge_20"] = [{"class": CLASSES[i], "support": int(sup[i]), "recall": round(float(rf[i]), 3)} for i in np.argsort(rf) if sup[i] >= 20][:8]
    (OUT / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("accuracy", "accuracy_ci95", "macro_f1", "ece", "crop_level_accuracy", "top3_accuracy")} for k, v in res["models"].items()}, indent=1))
    print(json.dumps({k: res[k] for k in ("agreement", "fusion_confidence_ge_tau_before_gates", "weakest_classes_fusion_recall_support_ge_20")}, indent=1))


if __name__ == "__main__":
    main()
