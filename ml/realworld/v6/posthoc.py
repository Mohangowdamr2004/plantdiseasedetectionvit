"""
posthoc.py -- V6 gap diagnosis and post-hoc decision experiments on CACHED features (no GPU, no training).

Inputs (ml/realworld/features, produced earlier by ml.realworld.extract): per set the model logits (full + flip), penultimate features, CLIP embedding, CLIP prompt
probabilities and quality metrics.  Sets used: v3_val_policy (FIT), v3_dev_test (REPORT; development data, NOT independent), v3_train (kNN reference only).
The sealed set is never read.

Adoption rule, declared BEFORE the run: a post-hoc method is adopted only if (a) its hyper-parameters were chosen on v3_val_policy only, (b) dev_test accuracy improves by
>= 1.5 points over the baseline with a paired-bootstrap 95 % CI of the difference that excludes 0, (c) dev_test macro-F1 does not decrease, and (d) the gain does not disappear when the
hyper-parameters are re-fitted on bootstrap resamples of v3_val_policy (stability).  Writes ml/reports/v6/posthoc.json.

    python -m ml.realworld.v6.posthoc
"""
import itertools
import json
import time

import numpy as np
from scipy.special import log_softmax, softmax

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.evaluate_models import CLASSES, CLS_CROP, CROPS, NC, feats, meta

OUT = PROJECT_ROOT / "ml" / "reports" / "v6"
CFG = json.load(open(PROJECT_ROOT / "backend" / "analysis_config_v3.json", encoding="utf-8"))
TEMP = CFG["temperatures"]
VIT, MNV = "vit_rw_v3", "mobilenetv2_rw_v3"
CLIPT = np.load(PROJECT_ROOT / "ml" / "realworld" / "v4" / "clip_crop_text.npz", allow_pickle=True)
rng = np.random.default_rng(20261116)


def load(name):
    m = meta(name)
    d = {"y": m["labels"].astype(int), "src": np.asarray(m["dataset"]).astype(str), "q": m["quality"], "clip_emb": m["clip_emb"], "clip_probs": m["clip_probs"], "paths": m["paths"]}
    for k in (VIT, MNV):
        f = feats(name, k)
        d[k] = (f["logits"] + f["logits_flip"]) / 2
        d[k + "_feat"] = f["feat"]
    return d


def clip_crop_logp(emb):
    """zero-shot CLIP crop log-probabilities over the 14 supported crops + 'other' (never fitted on anything)."""
    z = float(CLIPT["scale"]) * emb @ CLIPT["emb"].T
    p = softmax(z, axis=1)
    crops = [str(c) for c in CLIPT["crops"]]
    assert crops == CROPS, "crop order differs from the evaluation code"
    out = np.stack([p[:, CLIPT["group"] == gi].sum(1) for gi in range(len(crops))], 1)
    return np.log(np.clip(out, 1e-6, 1.0))             # [N, 14]


def metrics(y, pred):
    cm = np.zeros((NC, NC), int)
    np.add.at(cm, (y, pred), 1)
    tp, sup, pr = np.diag(cm), cm.sum(1), cm.sum(0)
    present = sup > 0
    p = np.divide(tp, pr, out=np.zeros(NC), where=pr > 0)
    r = np.divide(tp, sup, out=np.zeros(NC), where=sup > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(NC), where=(p + r) > 0)
    return {"acc": float(tp.sum() / sup.sum()), "macro_f1": float(f[present].mean()), "macro_recall": float(r[present].mean())}


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def diagnose(D, name, key):
    y, z = D["y"], D[key]
    pred = z.argmax(1)
    ok = pred == y
    out = {"accuracy": float(ok.mean())}
    out["crop_level_accuracy"] = float((CLS_CROP[pred] == CLS_CROP[y]).mean())
    err = ~ok
    wrong_crop = err & (CLS_CROP[pred] != CLS_CROP[y])
    healthy = np.array([c.endswith("___healthy") for c in CLASSES])
    out["errors"] = {"n": int(err.sum()), "wrong_crop": int(wrong_crop.sum()), "same_crop_other_class": int((err & ~wrong_crop).sum()),
                     "diseased_predicted_healthy": int((err & ~healthy[y] & healthy[pred]).sum()), "healthy_predicted_diseased": int((err & healthy[y] & ~healthy[pred]).sum()),
                     "healthy_predicted_other_healthy": int((err & healthy[y] & healthy[pred]).sum())}
    out["by_source"] = {s: {"n": int((D["src"] == s).sum()), "acc": round(float(ok[D["src"] == s].mean()), 4)} for s in sorted(set(D["src"]))}
    q = D["q"]
    for nm, v in (("min_side_px", q[:, 0]), ("sharpness", q[:, 1]), ("brightness", q[:, 2]), ("clip_leaf_prob", D["clip_probs"][:, :5].sum(1)), ("clip_plant_prob", D["clip_probs"][:, :12].sum(1))):
        qs = np.quantile(v, [0, 1 / 3, 2 / 3, 1.0])
        out.setdefault("accuracy_by_tercile", {})[nm] = [{"range": [round(float(qs[i]), 3), round(float(qs[i + 1]), 3)], "acc": round(float(ok[(v >= qs[i]) & (v <= qs[i + 1])].mean()), 4)} for i in range(3)]
    p = softmax(z / TEMP[key], axis=1)
    conf = p.max(1)
    out["confidence"] = {"mean_when_correct": round(float(conf[ok].mean()), 3), "mean_when_wrong": round(float(conf[err].mean()), 3), "ece_temperature_scaled": round(ece(conf, ok.astype(float)), 4)}
    out["per_crop"] = {CROPS[c]: {"n": int((CLS_CROP[y] == c).sum()), "acc": round(float(ok[CLS_CROP[y] == c].mean()), 4), "mean_conf": round(float(conf[CLS_CROP[y] == c].mean()), 3),
                                  "ece": round(ece(conf[CLS_CROP[y] == c], ok[CLS_CROP[y] == c].astype(float)), 3)} for c in range(len(CROPS)) if (CLS_CROP[y] == c).sum() >= 20}
    return out


def label_audit(D):
    """images on which BOTH models are very confident (calibrated >= 0.95) in the same class that differs from the label: candidates for an incorrect / ambiguous label.
    Listed for human review only; no label is changed anywhere."""
    pv, pm = softmax(D[VIT] / TEMP[VIT], 1), softmax(D[MNV] / TEMP[MNV], 1)
    a, b = pv.argmax(1), pm.argmax(1)
    sel = np.where((a == b) & (a != D["y"]) & (pv.max(1) >= 0.95) & (pm.max(1) >= 0.95))[0]
    return {"n_candidates": int(len(sel)), "share_of_set": round(len(sel) / len(D["y"]), 4),
            "by_source": {s: int((D["src"][sel] == s).sum()) for s in sorted(set(D["src"][sel]))},
            "examples": [{"path": str(D["paths"][i]), "label": CLASSES[D["y"][i]], "both_models_say": CLASSES[a[i]]} for i in sel[:40]]}


class Methods:
    """log-linear combination  s = a*log p_vit + (1-a)*log p_mnv  +  w*log p_clip_crop[crop(c)]  -  tau*log prior(c)  +  b*log p_knn(c)   (a=1,w=0,tau=0,b=0 is the baseline)."""
    def __init__(self, ref):
        cnt = np.bincount(ref["y"], minlength=NC).astype(float) + 1.0
        self.logprior = np.log(cnt / cnt.sum())
        self.ref_feat, self.ref_y = {k: ref[k + "_feat"] / np.linalg.norm(ref[k + "_feat"], axis=1, keepdims=True) for k in (VIT, MNV)}, ref["y"]

    def knn_logp(self, D, key, k=10, t=0.05):
        f = D[key + "_feat"] / np.linalg.norm(D[key + "_feat"], axis=1, keepdims=True)
        out = np.full((len(f), NC), 1e-3)
        for s in range(0, len(f), 512):
            sim = f[s:s + 512] @ self.ref_feat[key].T
            idx = np.argpartition(-sim, k, axis=1)[:, :k]
            sv = np.take_along_axis(sim, idx, 1)
            wgt = softmax(sv / t, axis=1)
            for i in range(len(idx)):
                np.add.at(out[s + i], self.ref_y[idx[i]], wgt[i])
        return np.log(out / out.sum(1, keepdims=True))

    def prepare(self, D):
        D["lp_vit"], D["lp_mnv"] = log_softmax(D[VIT] / TEMP[VIT], 1), log_softmax(D[MNV] / TEMP[MNV], 1)
        D["lp_crop"] = clip_crop_logp(D["clip_emb"])[:, CLS_CROP]            # [N, 36]
        D["lp_knn_vit"] = self.knn_logp(D, VIT)

    def score(self, D, a=1.0, w=0.0, tau=0.0, b=0.0, base="lp_vit"):
        s = a * D["lp_vit"] + (1 - a) * D["lp_mnv"] if base == "lp_vit" else D[base]
        return s + w * D["lp_crop"] - tau * self.logprior + b * D["lp_knn_vit"]


def paired_boot(y, p0, p1, n=2000):
    idx = rng.integers(0, len(y), (n, len(y)))
    c0, c1 = (p0 == y).astype(float), (p1 == y).astype(float)
    d = (c1[idx] - c0[idx]).mean(1)
    return [round(float(np.quantile(d, .025)), 4), round(float(np.quantile(d, .975)), 4)]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    V, T, R = load("v3_val_policy"), load("v3_dev_test"), load("v3_train")
    M = Methods(R)
    for D in (V, T):
        M.prepare(D)
    res = {"sets": {"fit": "v3_val_policy", "report": "v3_dev_test (development, NOT independent)", "knn_reference": "v3_train"}, "diagnosis": {}, "experiments": {}}
    for key in (VIT, MNV):
        res["diagnosis"][key] = {"dev_test": diagnose(T, "dev_test", key), "val_policy": {"accuracy": float((V[key].argmax(1) == V["y"]).mean())}}
    res["label_audit_dev_test"] = label_audit(T)

    base_v, base_t = V["lp_vit"].argmax(1), T["lp_vit"].argmax(1)
    grids = {
        "H1_logit_adjustment": dict(tau=[0, .25, .5, .75, 1.0, 1.5]),
        "H2_clip_crop_prior": dict(w=[0, .25, .5, .75, 1.0, 1.5, 2.0]),
        "H3_vit_mnv2_fusion": dict(a=[1.0, .9, .8, .7, .6, .5, .4, .3]),
        "H4_knn_blend": dict(b=[0, .25, .5, 1.0, 1.5]),
        "H5_fusion_plus_crop_prior_plus_la": dict(a=[1.0, .8, .6, .5], w=[0, .5, 1.0, 1.5], tau=[0, .5, 1.0]),
        "H6_all_four": dict(a=[1.0, .8, .6], w=[0, .5, 1.0], tau=[0, .5], b=[0, .5, 1.0]),
    }
    for name, g in grids.items():
        keys = list(g)
        best = None
        for vals in itertools.product(*[g[k] for k in keys]):
            kw = dict(zip(keys, vals))
            pv = M.score(V, **kw).argmax(1)
            m = metrics(V["y"], pv)
            if best is None or (m["acc"], m["macro_f1"]) > (best[1]["acc"], best[1]["macro_f1"]):
                best = (kw, m)
        kw = best[0]
        pt = M.score(T, **kw).argmax(1)
        mt = metrics(T["y"], pt)
        m0 = metrics(T["y"], base_t)
        # stability: re-fit on bootstrap resamples of val_policy, evaluate on dev_test
        accs = []
        for _ in range(12):
            bi = rng.integers(0, len(V["y"]), len(V["y"]))
            bb = None
            for vals in itertools.product(*[g[k] for k in keys]):
                kk = dict(zip(keys, vals))
                s = M.score(V, **kk)[bi].argmax(1)
                acc = (s == V["y"][bi]).mean()
                if bb is None or acc > bb[0]:
                    bb = (acc, kk)
            accs.append(float((M.score(T, **bb[1]).argmax(1) == T["y"]).mean()))
        diff = mt["acc"] - m0["acc"]
        ci = paired_boot(T["y"], base_t, pt)
        res["experiments"][name] = {"fitted_on_val_policy": kw, "val_policy": {"baseline": metrics(V["y"], base_v), "method": best[1]}, "dev_test": {"baseline": m0, "method": mt},
                                    "dev_test_acc_difference": round(diff, 4), "paired_bootstrap_95ci_of_difference": ci,
                                    "refit_on_12_val_bootstraps_dev_acc": {"mean": round(float(np.mean(accs)), 4), "sd": round(float(np.std(accs)), 4), "min": round(min(accs), 4)},
                                    "adopt": bool(diff >= 0.015 and ci[0] > 0 and mt["macro_f1"] >= m0["macro_f1"] and (np.mean(accs) - m0["acc"]) >= 0.01)}
        print(f"{name}: fit {kw}  val {best[1]['acc']:.4f} (base {res['experiments'][name]['val_policy']['baseline']['acc']:.4f})  dev {mt['acc']:.4f} (base {m0['acc']:.4f}) diff {diff:+.4f} CI {ci}"
              f" refit-mean {np.mean(accs):.4f}±{np.std(accs):.4f} adopt={res['experiments'][name]['adopt']}", flush=True)
    # the same methods for the secondary model alone
    base_m_t = T["lp_mnv"].argmax(1)
    mv = {}
    for nm, kw in (("clip_crop_prior", [dict(w=w) for w in (0, .5, 1, 1.5, 2)]), ("logit_adjustment", [dict(tau=t) for t in (0, .5, 1, 1.5)])):
        best = max(kw, key=lambda k: (metrics(V["y"], M.score(V, base="lp_mnv", **k).argmax(1))["acc"]))
        pt = M.score(T, base="lp_mnv", **best).argmax(1)
        mv[nm] = {"fitted_on_val_policy": best, "dev_test_acc": round(metrics(T["y"], pt)["acc"], 4), "dev_test_baseline": round(metrics(T["y"], base_m_t)["acc"], 4),
                  "paired_bootstrap_95ci_of_difference": paired_boot(T["y"], base_m_t, pt)}
        print("MobileNetV2 alone", nm, mv[nm], flush=True)
    res["mobilenetv2_alone"] = mv
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT / "posthoc.json", "w", encoding="utf-8"), indent=1)
    print("wrote", OUT / "posthoc.json")


if __name__ == "__main__":
    main()
