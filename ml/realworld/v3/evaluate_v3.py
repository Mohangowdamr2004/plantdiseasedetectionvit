"""
evaluate_v3.py  (Phases 2-3 evaluation)
---------------------------------------
Evaluates a model (or a soft-vote ensemble) from CACHED features (ml/realworld/features, see ml/realworld/extract.py) under the three-state policy.

  stage dev     fits ON v3_val_policy ONLY: view (full | tta_flip, by macro-F1), per-model temperature (NLL), and the CONFIRMED threshold tau (the smallest confidence whose precision on
                val_policy is >= --target with >= --min-confirmed confirmed images). Then evaluates on the DEVELOPMENT sets: v3_dev_test (influenced earlier development: NOT final),
                v3_val_model, the unsupported / unrelated negatives (test halves) and PlantVillage test. Writes policy_<tag>.json (the candidate frozen policy).
  stage locked  refuses to run unless ml/realworld/locked_eval/frozen.json exists and matches the policy file and the checkpoint hashes; applies the frozen policy ONCE to v3_locked_test.
                Classes with < 30 independent locked images are reported 'not evaluated'. Tiers S / V / F are reported separately and never pooled into one headline.

States  REJECTED   image quality below the validated thresholds, or CLIP plant probability below the validated threshold (backend/validation_artifacts/validation_config.json)
        CONFIRMED  not rejected and calibrated confidence >= tau
        UNCERTAIN  not rejected, confidence < tau
Not implemented here: the classifier-embedding domain detectors of the original pipeline (they are fitted per checkpoint); that gate is therefore NOT part of these figures.

    python -m ml.realworld.v3.evaluate_v3 --stage dev --models vit_rw_v3 --tag vit_v3
"""
import argparse
import csv
import hashlib
import json
import os
import time

import numpy as np
from scipy.special import softmax

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.ood.plant_presence import group_scores
from ml.realworld import metrics as M
from ml.realworld.evaluate_models import CLASSES, CLS_CROP, CROPS, NC, feats, meta, view_logits
from ml.realworld.extract import MODELS

REP = PROJECT_ROOT / "ml" / "reports" / "realworld_v3"
LOCKED = PROJECT_ROOT / "ml" / "realworld" / "locked_eval"
PART = PROJECT_ROOT / "ml" / "realworld" / "data_v3" / "partitions_v3.csv"
VCFG = json.load(open(PROJECT_ROOT / "backend" / "validation_artifacts" / "validation_config.json", encoding="utf-8"))
MIN_SIDE, SHARP, DARK = VCFG["quality"]["min_side"], VCFG["quality"]["min_sharpness"], VCFG["quality_dark"]["min_brightness"]
PLANT_T = VCFG["clip"]["thresholds"]["plant_prob"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ckpt_file(mid):
    kind, ck = MODELS[mid]
    p = PROJECT_ROOT / ck
    return p / "model.safetensors" if p.is_dir() else p


def load(set_name, mids, view):
    m = meta(set_name)
    logits = [view_logits(feats(set_name, mid), view) for mid in mids]
    plant = group_scores(m["clip_probs"])["plant"]
    q = m["quality"]
    return {"y": m["labels"].astype(int), "logits": logits, "plant": plant, "quality": q, "paths": [str(p) for p in m["paths"]], "dataset": [str(d) for d in m["dataset"]]}


def calibrated(d, temps):
    P = np.mean([softmax(l / t, axis=1) for l, t in zip(d["logits"], temps)], axis=0)
    return P


def rejected(d):
    q = d["quality"]
    return (q[:, 0] < MIN_SIDE) | (q[:, 1] < SHARP) | (q[:, 2] < DARK) | (d["plant"] < PLANT_T)


def states(d, temps, tau):
    P = calibrated(d, temps)
    conf, pred = P.max(1), P.argmax(1)
    rej = rejected(d)
    st = np.where(rej, "REJECTED", np.where(conf >= tau, "CONFIRMED", "UNCERTAIN"))
    return P, conf, pred, st


def choose_tau(conf, correct, rej, target, min_conf):
    ok = ~rej
    best = None
    for t in np.unique(np.round(np.concatenate([conf[ok], [1.0]]), 4)):
        sel = ok & (conf >= t)
        n = int(sel.sum())
        if n >= min_conf and correct[sel].mean() >= target:
            best = float(t)
            break
    return best


def eval_supported(d, temps, tau, tier_of=None):
    P, conf, pred, st = states(d, temps, tau)
    y = d["y"]
    correct = pred == y
    n = len(y)
    conf_sel = st == "CONFIRMED"
    out = {"n": n, "classifier_accuracy": M.rate(correct.sum(), n),
           "crop_level_accuracy": M.rate((CLS_CROP[pred] == CLS_CROP[y]).sum(), n),
           "states": {s: int((st == s).sum()) for s in ("CONFIRMED", "UNCERTAIN", "REJECTED")},
           "confirmed_coverage": M.rate(conf_sel.sum(), n), "accuracy_among_confirmed": M.rate(correct[conf_sel].sum(), conf_sel.sum()),
           "end_to_end_correct_confirmed": M.rate((correct & conf_sel).sum(), n), "false_rejection_of_supported": M.rate((st == "REJECTED").sum(), n),
           "ece": M.ece(conf, correct), "nll": float(-np.log(np.maximum(P[np.arange(n), y], 1e-12)).mean())}
    pr = M.prf(y, pred, NC)
    pc = pr["per_class"]
    out.update(macro_precision=pr["macro_precision"], macro_recall=pr["macro_recall"], macro_f1=pr["macro_f1"], n_classes_present=pr["n_classes_present"])
    out["per_class"] = {}
    for c in range(NC):
        sup = int(pc["support"][c])
        if sup:
            k = int(round(pc["recall"][c] * sup))
            out["per_class"][CLASSES[c]] = {"n": sup, "recall": M.rate(k, sup), "precision": float(pc["precision"][c]), "f1": float(pc["f1"][c]),
                                            "evaluated": sup >= 30, "confirmed_n": int(((y == c) & conf_sel).sum())}
    by = {}
    for i, ds in enumerate(d["dataset"]):
        by.setdefault(ds, []).append(i)
    out["by_source"] = {k: {"n": len(v), "accuracy": M.rate(correct[v].sum(), len(v)), "confirmed_accuracy": M.rate(correct[v][conf_sel[v]].sum(), conf_sel[v].sum())} for k, v in by.items()}
    if tier_of:
        tiers = np.array([tier_of.get(p, "") for p in d["paths"]])
        out["by_tier"] = {t: {"n": int((tiers == t).sum()), "accuracy": M.rate(correct[tiers == t].sum(), (tiers == t).sum()),
                              "confirmed_coverage": M.rate(conf_sel[tiers == t].sum(), (tiers == t).sum()),
                              "accuracy_among_confirmed": M.rate(correct[(tiers == t) & conf_sel].sum(), (conf_sel & (tiers == t)).sum())} for t in sorted(set(tiers)) if t}
    cm = pr["cm"]
    return out, cm, pred, st


def eval_negative(d, temps, tau):
    P, conf, pred, st = states(d, temps, tau)
    n = len(conf)
    return {"n": n, "false_acceptance_confirmed": M.rate((st == "CONFIRMED").sum(), n), "not_rejected": M.rate((st != "REJECTED").sum(), n),
            "states": {s: int((st == s).sum()) for s in ("CONFIRMED", "UNCERTAIN", "REJECTED")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "locked"], required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--min-confirmed", type=int, default=40)
    ap.add_argument("--max-fa-unsup", type=float, default=0.05, help="max share of unsupported-crop field photographs (dev half) that may be CONFIRMED")
    ap.add_argument("--max-fa-unrel", type=float, default=0.02, help="max share of unrelated photographs (dev half) that may be CONFIRMED")
    args = ap.parse_args()
    mids = args.models
    REP.mkdir(parents=True, exist_ok=True)
    pol_path = REP / f"policy_{args.tag}.json"

    if args.stage == "dev":
        # ---- fit on val_policy only ----
        best = None
        for view in ("full", "tta_flip"):
            vp = load("v3_val_policy", mids, view)
            temps = [M.fit_temperature(l, vp["y"]) for l in vp["logits"]]
            P = calibrated(vp, temps)
            f1 = M.prf(vp["y"], P.argmax(1), NC)["macro_f1"]
            if best is None or f1 > best[0]:
                best = (f1, view, temps, vp)
        f1, view, temps, vp = best
        P = calibrated(vp, temps)
        conf, pred = P.max(1), P.argmax(1)
        # tau: smallest confidence with precision >= target on val_policy AND false acceptance (CONFIRMED) <= the stated limits on the unsupported / unrelated DEVELOPMENT halves
        neg = {n: load(n, mids, view) for n in ("unsup_dev", "unrel_dev")}
        negc = {n: (calibrated(d, temps).max(1), rejected(d)) for n, d in neg.items()}
        tau, ok_v = None, ~rejected(vp)
        for t in np.unique(np.round(np.concatenate([conf[ok_v], [1.0]]), 4)):
            sel = ok_v & (conf >= t)
            fa_u = ((~negc["unsup_dev"][1]) & (negc["unsup_dev"][0] >= t)).mean()
            fa_r = ((~negc["unrel_dev"][1]) & (negc["unrel_dev"][0] >= t)).mean()
            if sel.sum() >= args.min_confirmed and (pred[sel] == vp["y"][sel]).mean() >= args.target and fa_u <= args.max_fa_unsup and fa_r <= args.max_fa_unrel:
                tau = float(t)
                break
        pol = {"tag": args.tag, "models": mids, "view": view, "temperatures": temps, "target_precision_on_val_policy": args.target, "max_false_accept_unsup_dev": args.max_fa_unsup, "max_false_accept_unrel_dev": args.max_fa_unrel, "tau": tau if tau is not None else 1.01,
               "tau_reached_target": tau is not None, "val_policy_macro_f1": f1, "val_policy_n": len(vp["y"]), "quality": {"min_side": MIN_SIDE, "sharpness": SHARP, "brightness": DARK},
               "plant_prob_threshold": PLANT_T, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "checkpoints_sha256": {m: sha(ckpt_file(m)) for m in mids}, "partition_sha256": sha(PART)}
        json.dump(pol, open(pol_path, "w"), indent=1)
        res = {"policy": pol, "stage": "dev", "note": "DEVELOPMENT evaluation: v3_dev_test influenced earlier development and is not an independent final test"}
        for name in ("v3_val_policy", "v3_val_model", "v3_dev_test"):
            d = load(name, mids, view)
            r, cm, pred, st = eval_supported(d, temps, pol["tau"])
            res[name] = r
            if name == "v3_dev_test":
                with open(REP / f"confusion_{args.tag}_dev_test.csv", "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["true\\pred"] + CLASSES)
                    for i, row in enumerate(cm):
                        w.writerow([CLASSES[i]] + list(map(int, row)))
        for name in ("unsup_test", "unrel_test", "unsup_dev", "unrel_dev"):
            res[name] = eval_negative(load(name, mids, view), temps, pol["tau"])
        try:
            r, _, _, _ = eval_supported(load("pv_test", mids, view), temps, pol["tau"])
            res["pv_test_laboratory"] = {k: r[k] for k in ("n", "classifier_accuracy", "confirmed_coverage", "accuracy_among_confirmed")}
        except FileNotFoundError:
            res["pv_test_laboratory"] = "features not extracted"
        json.dump(res, open(REP / f"eval_{args.tag}_dev.json", "w"), indent=1, default=float)
        print(json.dumps({k: res[k] for k in ("policy",)}, indent=1)[:1500])
        for name in ("v3_val_policy", "v3_dev_test"):
            r = res[name]
            print(f"{name}: n={r['n']} acc {M.fmt(r['classifier_accuracy'])} | macroF1 {r['macro_f1']:.3f} | confirmed {M.fmt(r['confirmed_coverage'])} | acc among confirmed {M.fmt(r['accuracy_among_confirmed'])} | ECE {r['ece']:.3f}")
        for name in ("unsup_test", "unrel_test"):
            print(f"{name}: false acceptance (CONFIRMED) {M.fmt(res[name]['false_acceptance_confirmed'])}; not rejected {M.fmt(res[name]['not_rejected'])}")
        return

    # ---------------- locked stage ----------------
    fr = LOCKED / "frozen.json"
    if not fr.is_file() or os.environ.get("PLANTIFY_LOCKED_EVAL") != "1":
        raise SystemExit("REFUSED: locked evaluation needs ml/realworld/locked_eval/frozen.json and PLANTIFY_LOCKED_EVAL=1")
    frozen = json.load(open(fr))
    pol = json.load(open(pol_path))
    fp = frozen["policies"].get(args.tag)
    if (fp is None or fp["policy_sha256"] != sha(pol_path) or any(fp["checkpoints_sha256"].get(m) != sha(ckpt_file(m)) for m in mids) or frozen["partition_sha256"] != sha(PART)
            or any(sha(PROJECT_ROOT / c) != h for c, h in frozen["code_sha256"].items())):
        raise SystemExit("REFUSED: policy, checkpoints, partition file or evaluation code differ from what was frozen")
    done = LOCKED / f"evaluated_{args.tag}.json"
    if done.exists():
        raise SystemExit(f"REFUSED: {args.tag} was already evaluated on the locked set ({done}); it is evaluated once")
    tier_of = {str(PROJECT_ROOT / r["path"]): r["tier"] for r in csv.DictReader(open(PART, encoding="utf-8")) if r["role"] == "locked_test"}
    d = load("v3_locked_test", mids, pol["view"])
    r, cm, pred, st = eval_supported(d, pol["temperatures"], pol["tau"], tier_of)
    for c, v in r["per_class"].items():
        if not v["evaluated"]:
            v["status"] = "NOT EVALUATED (< 30 independent locked images)"
    res = {"stage": "locked", "policy": pol, "result": r, "note": "evaluated once with the frozen policy; tiers S/V/F must be read separately"}
    json.dump(res, open(REP / f"eval_{args.tag}_locked.json", "w"), indent=1, default=float)
    json.dump({"evaluated": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": args.tag}, open(done, "w"))
    print(f"LOCKED n={r['n']} acc {M.fmt(r['classifier_accuracy'])} | confirmed {M.fmt(r['confirmed_coverage'])} | among confirmed {M.fmt(r['accuracy_among_confirmed'])}")
    for t, v in r.get("by_tier", {}).items():
        print(f"  tier {t}: n={v['n']} acc {M.fmt(v['accuracy'])}")


if __name__ == "__main__":
    main()
