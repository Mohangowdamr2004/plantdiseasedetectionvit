"""
tiers.py -- V7: can the user-facing result be split into five understandable tiers WITHOUT touching the CONFIRMED rule?

    CONFIRMED          unchanged V6 rule (quality + plant gate, fused confidence >= tau, both veto-only safety gates)
    PROBABLE           NOT confirmed; fused confidence in [p_lo, tau), both models name the same class, safety gates do not object
    UNSUPPORTED        a prediction that reaches the confirmation confidence tau but that a veto-only safety gate stopped (CLIP disagrees with the predicted crop / the photo is unlike the
                       training images of the class): the photo may show an unsupported plant or an unusual photo style.  Only this high-confidence case is labelled: for lower confidences the gates
                       flag too many genuine in-scope field photographs (measured: 30 % of dev_test) for the label to be fair.
    UNSUITABLE         rejected before diagnosis (quality gate or plant-presence gate)
    UNCERTAIN          everything else

p_lo is fitted on v3_val_policy ONLY (smallest value for which the PROBABLE band is >= 85 % correct there with >= 60 predictions), then reported once on v3_dev_test (development, NOT
independent) and on the three unsupported / unrelated development sets (how often those would be labelled CONFIRMED or PROBABLE).  Writes ml/reports/v7/tiers.json.
    python -m ml.realworld.v7.tiers
"""
import json

import numpy as np
from scipy.special import log_softmax, softmax

from backend.services.domain_gates import V3Gates
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.evaluate_models import CLS_CROP
from ml.realworld.v6.policy_fused import G, rejected
from ml.realworld.v6.posthoc import CFG, MNV, TEMP, VIT, load
from ml.realworld.v7.analyze_tta import load_served

W, TAU = CFG["fusion"]["weights"], CFG["fusion"]["tau"]
TARGET, MIN_N = 0.85, 60


def decide(D, gates, z=None):
    """z: optional {model: logits} of the SERVED views (crop-view fusion); default = the cached full + flip view of D"""
    zv, zm = (z[VIT], z[MNV]) if z is not None else (D[VIT], D[MNV])
    lv, lm = log_softmax(zv / TEMP[VIT], 1), log_softmax(zm / TEMP[MNV], 1)
    P = softmax(W[VIT] * lv + W[MNV] * lm, axis=1)
    pred, conf = P.argmax(1), P.max(1)
    agree = (lv.argmax(1) == pred) & (lm.argmax(1) == pred)
    ok = np.ones(len(pred), bool)
    for i in np.where(conf >= 0.5)[0]:           # veto gates only matter for confident-looking predictions
        ok[i] = gates.check(D["clip_emb"][i], D[VIT + "_feat"][i], int(pred[i]))[0]
    return dict(pred=pred, conf=conf, agree=agree, gate_ok=ok, rej=rejected(D), P=P)


def tiers(S, p_lo):
    t = np.full(len(S["pred"]), "UNCERTAIN", dtype=object)
    conf, ok, ag = S["conf"], S["gate_ok"], S["agree"]
    t[(conf >= p_lo) & (conf < TAU) & ok & ag] = "PROBABLE"
    t[(conf >= TAU) & ok] = "CONFIRMED"
    t[(conf >= TAU) & ~ok] = "UNSUPPORTED"
    t[S["rej"]] = "UNSUITABLE"
    return t


def summarize(t, y, pred):
    n = len(t)
    out = {}
    for k in ("CONFIRMED", "PROBABLE", "UNCERTAIN", "UNSUPPORTED", "UNSUITABLE"):
        m = t == k
        out[k] = {"share": round(float(m.mean()), 4), "n": int(m.sum()), "accuracy": (round(float((pred[m] == y[m]).mean()), 4) if (m.any() and y is not None) else None)}
    return out


def main():
    gates = V3Gates(PROJECT_ROOT / "backend" / G["assets"], G["delta_a_crop_agreement"], G["delta_b_class_similarity"], CLS_CROP, k=G["k"])
    (V, zv_), (T, zt_) = load_served("v3_val_policy"), load_served("v3_dev_test")
    SV, ST = decide(V, gates, zv_), decide(T, gates, zt_)
    best = None
    grid = {}
    for p in np.round(np.arange(0.50, TAU, 0.02), 3):
        t = tiers(SV, p)
        m = t == "PROBABLE"
        acc = float((SV["pred"][m] == V["y"][m]).mean()) if m.any() else float("nan")
        grid[float(p)] = {"n_probable": int(m.sum()), "accuracy": round(acc, 4) if m.any() else None}
        if best is None and m.sum() >= MIN_N and acc >= TARGET:
            best = float(p)
    out = {"note": "development data; p_lo fitted on v3_val_policy only", "tau": TAU, "target_accuracy": TARGET, "p_lo": best, "grid_val_policy": grid}
    if best is None:
        json.dump(out, open(PROJECT_ROOT / "ml/reports/v7/tiers.json", "w", encoding="utf-8"), indent=1)
        print("no p_lo reaches the target; PROBABLE tier NOT adopted")
        return
    out["val_policy"] = summarize(tiers(SV, best), V["y"], SV["pred"])
    out["dev_test"] = summarize(tiers(ST, best), T["y"], ST["pred"])
    out["negatives"] = {}
    for nm in ("unsup_dev", "unrel_dev", "unsup_test", "unrel_test", "v4_unsupcrop_test"):
        D, z_ = load_served(nm)
        S = decide(D, gates, z_)
        out["negatives"][nm] = {"n": int(len(S["pred"])), **{k: v["share"] for k, v in summarize(tiers(S, best), None, S["pred"]).items()}}
    # per-crop sanity: PROBABLE accuracy by predicted crop (dev_test)
    t = tiers(ST, best)
    m = t == "PROBABLE"
    crops = {}
    for c in sorted(set(CLS_CROP[ST["pred"][m]])):
        mm = m & (CLS_CROP[ST["pred"]] == c)
        if mm.sum() >= 10:
            crops[int(c)] = {"n": int(mm.sum()), "accuracy": round(float((ST["pred"][mm] == T["y"][mm]).mean()), 3)}
    out["dev_test_probable_by_crop_index"] = crops
    # top-k accuracy of the fused distribution, for the 'Uncertain' guidance ("the answer is among the top 3")
    rank = np.argsort(-ST["P"], 1)
    out["dev_test_topk"] = {f"top{k}": round(float(np.mean([T["y"][i] in rank[i, :k] for i in range(len(T["y"]))])), 4) for k in (1, 2, 3, 5)}
    uncertain = t == "UNCERTAIN"
    out["dev_test_topk_among_uncertain"] = {f"top{k}": round(float(np.mean([T["y"][i] in rank[i, :k] for i in np.where(uncertain)[0]])), 4) for k in (1, 2, 3)}
    json.dump(out, open(PROJECT_ROOT / "ml/reports/v7/tiers.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: out[k] for k in ("p_lo", "val_policy", "dev_test", "negatives", "dev_test_topk", "dev_test_topk_among_uncertain")}, indent=1))


if __name__ == "__main__":
    main()
