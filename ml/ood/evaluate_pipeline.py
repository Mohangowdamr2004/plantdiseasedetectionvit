"""
evaluate_pipeline.py
--------------------
End-to-end evaluation of the image-validation pipeline: applies ml.ood.decision.decide -- the exact function the backend applies -- with the
thresholds in backend/validation_artifacts/validation_config.json to the cached features of every held-out evaluation set.

Error rates (reported per model, with Wilson 95 % intervals):
  false rejection (FRR)   supported PlantVillage TEST leaf photographs that do NOT end in an accepted state (SUPPORTED/HEALTHY_PREDICTION)
  false acceptance (FAR)  unrelated images (OOD TEST half only) that DO end in an accepted state, i.e. would be shown as a confirmed diagnosis
  field photographs       PlantDoc (supported crops, in the wild): acceptance rate and classification accuracy of accepted vs all
  degraded images         PlantVillage test images blurred / down-scaled by the amounts found damaging in ml/ood/quality_study.py: share
                          that end in LOW_QUALITY_IMAGE and share that are still accepted
UNCERTAIN_PREDICTION counts as "not accepted" (no confirmed diagnosis is shown). The unrelated-image DEV half was used for choosing methods/operating
points in evaluate_ood.py and is NOT used here.

    python -m ml.ood.evaluate_pipeline [--models vit mobilenetv2 cnn vit_legacy]
Writes ml/reports/ood/pipeline_<model>.json and ml/reports/ood/pipeline_summary.json
"""

import argparse
import csv
import json
import random
from collections import Counter

import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy.special import softmax

from ml.common.labels import parse_label
from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping, load_split
from ml.evaluation.evaluate_model import load_for_eval
from ml.ood import decision as D
from ml.ood import scores as S
from ml.ood.embedding import Blur, Downscale, extract, make_transform
from ml.ood.evaluate_ood import ARTIFACTS, CATEGORIES, REPORTS, load_npz, ood_meta, rate
from ml.ood.extract_features import FEATURES, MODELS
from ml.ood.plant_presence import PlantPresenceDetector, group_scores
from ml.ood.quality import min_side, sharpness

SETS = ("test", "ood", "field", "extra")


def quality_table(paths_by_set):
    cache = FEATURES / "quality.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["table"].item()
    table = {}
    for paths in paths_by_set.values():
        for p in paths:
            if p not in table:
                with Image.open(p) as im:
                    img = im.convert("RGB")
                table[p] = (min_side(img), sharpness(img))
    np.savez(cache, table=np.array(table, dtype=object))
    return table


def scorer(entry):
    """Same OOD scoring as the backend (ValidationService._scorer), vectorised over rows."""
    m = entry["method"]
    if m.startswith("maha") or m == "cosine":
        state = dict(np.load(ARTIFACTS / entry["artifact"]))
        det = S.Mahalanobis.from_state(state) if m.startswith("maha") else S.CosinePrototype.from_state(state)
        return lambda feats, logits: det.score(feats)
    return {"msp": lambda f, l: S.msp(l), "max_logit": lambda f, l: S.max_logit(l), "energy": lambda f, l: S.energy(l),
            "msp_calibrated": lambda f, l: softmax(l / entry["temperature"], axis=1).max(1)}[m]


def run_decisions(logits, feats, clip_scores, quality, entry, cfg, healthy_mask):
    th_q = cfg["quality"]
    ood = scorer(entry)(feats, logits)
    cal = softmax(logits / entry["temperature"], axis=1).max(1)
    th = {"plant_prob": cfg["clip"]["thresholds"]["plant_prob"], "leaf_prob": cfg["clip"]["thresholds"]["leaf_prob"],
          "ood": entry["thresholds"]["ood"], "confidence": entry["thresholds"]["confidence"]}
    states = []
    for i in range(len(logits)):
        qf = []
        if quality[i][0] < th_q["min_side"]:
            qf.append("low_resolution")
        if quality[i][1] < th_q["min_sharpness"]:
            qf.append("blurry")
        state, _ = D.decide(quality_failures=qf, plant_prob=float(clip_scores["plant"][i]), leaf_prob=float(clip_scores["leaf"][i]),
                            ood_score=float(ood[i]), calibrated_confidence=float(cal[i]), predicted_healthy=bool(healthy_mask[i]), thresholds=th)
        states.append(state)
    return np.array(states), ood, cal


def counts(states):
    c = Counter(states.tolist())
    return {s: int(c.get(s, 0)) for s in D.ALL_STATES if c.get(s, 0)}


def accepted(states):
    return np.isin(states, D.ACCEPTED_STATES)


def evaluate(name, classes, cfg, clip_cache, quality, degraded_cfg):
    entry = cfg["models"][name]
    healthy_cls = np.array([parse_label(c)["is_healthy"] for c in classes])
    D_ = {s: load_npz(name, s) for s in SETS}
    cat, half = ood_meta()
    tst = half == "test"
    out = {"model": name, "method": entry["method"], "thresholds": entry["thresholds"], "quality_thresholds": cfg["quality"], "clip_thresholds": cfg["clip"]["thresholds"]}
    st = {}
    for s in SETS:
        d = D_[s]
        paths = [str(p) for p in d["paths"]]
        q = [quality[p] for p in paths]
        st[s], _, _ = run_decisions(d["logits"], d["features"], clip_cache[s], q, entry, cfg, healthy_cls[d["logits"].argmax(1)])

    # ----- supported leaves (PlantVillage test split): false rejection -----
    t = D_["test"]
    ok = accepted(st["test"])
    y, pred = t["labels"], t["logits"].argmax(1)
    out["supported_leaves_test"] = {"n": int(len(y)), "state_counts": counts(st["test"]), "false_rejection": rate((~ok).sum(), len(y)),
                                    "accuracy_all": float((pred == y).mean()), "accuracy_when_accepted": float((pred[ok] == y[ok]).mean()),
                                    "healthy_true_classes": {"n": int(healthy_cls[y].sum()), "false_rejection": rate((~ok[healthy_cls[y]]).sum(), int(healthy_cls[y].sum()))},
                                    "diseased_true_classes": {"n": int((~healthy_cls[y]).sum()), "false_rejection": rate((~ok[~healthy_cls[y]]).sum(), int((~healthy_cls[y]).sum()))}}
    # ----- unrelated images (OOD TEST half): false acceptance -----
    so = st["ood"]
    per = {}
    for c in CATEGORIES:
        mk = tst & (cat == c)
        per[c] = {"n": int(mk.sum()), "state_counts": counts(so[mk]), "false_acceptance": rate(accepted(so[mk]).sum(), int(mk.sum()))}
    out["unrelated_test_half"] = {"by_category": per, "pooled_false_acceptance": rate(accepted(so[tst]).sum(), int(tst.sum())),
                                  "non_leaf_only_false_acceptance": rate(accepted(so[tst & (cat != "unfamiliar_leaves")]).sum(), int((tst & (cat != "unfamiliar_leaves")).sum()))}
    # ----- field photographs of supported crops -----
    f = D_["field"]
    fy, fp, fok = f["labels"], f["logits"].argmax(1), accepted(st["field"])
    m = fy >= 0
    out["field_photographs"] = {"n": int(len(fy)), "state_counts": counts(st["field"]), "accepted": rate(fok.sum(), len(fy)),
                                "accuracy_all_mapped": rate((fp[m] == fy[m]).sum(), int(m.sum())),
                                "accuracy_when_accepted": rate((fp[m & fok] == fy[m & fok]).sum(), int((m & fok).sum())),
                                "accuracy_when_not_accepted": rate((fp[m & ~fok] == fy[m & ~fok]).sum(), int((m & ~fok).sum()))}
    e = D_["extra"]
    out["extra_supported_crop_photos"] = {"n": int(len(e["labels"])), "state_counts": counts(st["extra"])}
    # ----- controlled degradations of supported leaves -----
    if degraded_cfg:
        kind, ckpt = MODELS[name]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fn, model, info = load_for_eval(kind, PROJECT_ROOT / ckpt, device)
        tf = make_transform(info["image_size"], info["mean"], info["std"])
        samp = degraded_cfg["samples"]
        deg = {}
        for label, pre in degraded_cfg["levels"]:
            f_, l_ = extract(fn, model, [p for p in samp], tf, device, 32, 4, pre=pre)
            imgs = [pre(Image.open(p).convert("RGB")) for p in samp]
            clipd = degraded_cfg["clip"].scores(imgs)
            q = [(min_side(i), sharpness(i)) for i in imgs]
            s_, _, _ = run_decisions(l_, f_, clipd, q, entry, cfg, healthy_cls[l_.argmax(1)])
            deg[label] = {"n": len(samp), "state_counts": counts(s_), "low_quality": rate((s_ == D.LOW_QUALITY_IMAGE).sum(), len(samp)),
                          "still_accepted_as_diagnosis": rate(accepted(s_).sum(), len(samp))}
        out["degraded_supported_leaves"] = deg
        del model, fn
        torch.cuda.empty_cache()
    json.dump(out, open(REPORTS / f"pipeline_{name}.json", "w", encoding="utf-8"), indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--no-degraded", action="store_true")
    args = ap.parse_args()
    classes, _ = load_class_mapping()
    cfg = json.load(open(ARTIFACTS / "validation_config.json", encoding="utf-8"))
    paths_by_set = {s: [str(p) for p in np.load(FEATURES / "mobilenetv2" / f"{s}.npz")["paths"]] for s in SETS}
    quality = quality_table(paths_by_set)
    clip_cache = {s: group_scores(np.load(FEATURES / "clip" / f"{s}.npz")["prompt_probs"]) for s in SETS}
    degraded = None
    if not args.no_degraded and cfg["quality"].get("min_side") and cfg["quality"].get("min_sharpness") is not None:
        qs = json.load(open(REPORTS / "quality_study.json", encoding="utf-8"))
        test, _ = load_split("test", allow_test=True)
        rng = random.Random(11)
        samp = [s.path for s in rng.sample(test, 300)]
        sig, side = qs["damaging_sigma"], qs["min_side"]
        levels = []
        if sig:
            levels += [(f"blur_sigma_{sig / 2:g} (mild: should still be accepted)", Blur(sig / 2)), (f"blur_sigma_{sig:g}", Blur(sig)),
                       (f"blur_sigma_{min(2 * sig, 8):g}", Blur(min(2 * sig, 8)))]
        levels += [(f"downscaled_{side + 32}px (mild: should still be accepted)", Downscale(side + 32)),
                   (f"downscaled_{max(16, side // 2)}px", Downscale(max(16, side // 2))), (f"downscaled_{max(16, side // 4)}px", Downscale(max(16, side // 4)))]
        degraded = {"samples": samp, "levels": levels, "clip": PlantPresenceDetector("cuda" if torch.cuda.is_available() else "cpu")}
    summary = {}
    for name in args.models:
        r = evaluate(name, classes, cfg, clip_cache, quality, degraded)
        summary[name] = {"false_rejection_supported_test": r["supported_leaves_test"]["false_rejection"],
                         "false_acceptance_unrelated_pooled": r["unrelated_test_half"]["pooled_false_acceptance"],
                         "false_acceptance_non_leaf_only": r["unrelated_test_half"]["non_leaf_only_false_acceptance"],
                         "field_accepted": r["field_photographs"]["accepted"]}
        print(name, json.dumps({k: v["rate"] for k, v in summary[name].items()}), flush=True)
    json.dump(summary, open(REPORTS / "pipeline_summary.json", "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
