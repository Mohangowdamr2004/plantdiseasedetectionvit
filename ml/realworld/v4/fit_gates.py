"""
fit_gates.py  (Priority 1: unsupported-image safety)
----------------------------------------------------
Two additional gates that can only REMOVE a CONFIRMED verdict (CONFIRMED -> UNCERTAIN); tau, temperature and the quality / plant-presence rejection are the frozen v3 values and are never lowered:

  A  crop agreement   zero-shot CLIP ViT-B/32 over crop names (ml/realworld/v4/clip_crop_text.py): a = P(classifier's predicted crop | image). CONFIRMED needs a >= delta_a.
  B  class similarity feature-space nearest-neighbour check: b = mean cosine similarity of the image's embedding (the classifier's own penultimate layer) to its k=5 nearest TRAINING embeddings of the
                      predicted class. CONFIRMED needs b >= delta_b.

Fitting rule (declared before any result was looked at; DEVELOPMENT data only):
  fit sets      supported: v3_val_policy.   negatives: unsup_dev (old, split into 'unsupported crop' / 'unsupported condition of a supported crop'), v4_unsupcrop_dev (independent crops, DEV half), unrel_dev.
  objective     minimise the mean false-CONFIRMED rate over the four negative groups, subject to keeping >= RETENTION (0.85) of the base policy's CORRECT confirmed images on v3_val_policy.
  frozen        the thresholds are written to gate_policy_<tag>.json and then evaluated on: v4_unsupcrop_test (crops never in the gate's vocabulary), unsup_test, unrel_test, v3_dev_test (supported; development).
Coverage, accuracy among CONFIRMED and false CONFIRMED are always reported together, before and after.
    python -m ml.realworld.v4.fit_gates --tag vit_v3
"""
import argparse
import csv
import json
import time

import numpy as np

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld import metrics as M
from ml.realworld.evaluate_models import CLASSES, CLS_CROP, CROPS
from ml.realworld.v3 import evaluate_v3 as E
from ml.realworld.v4.sets_v4 import get_set

OUT = PROJECT_ROOT / "ml" / "reports" / "realworld_v4"
RETENTION = 0.85
SUP_HOSTS = {"apple", "bell pepper", "blueberry", "cherry", "citrus", "corn", "grape", "peach", "potato", "raspberry", "soybean", "squash", "strawberry", "tomato"}


def old_unsup_category(row):
    ds, cat = row["dataset"], row["source_category"]
    if ds == "plantwild":
        return "crop" if cat.startswith("unsupported_crop") else "cond"
    if ds == "plantseg":
        return "cond" if cat.split(":")[0].strip().lower() in SUP_HOSTS else "crop"
    if ds == "plantpathology2021":
        return "cond"
    if ds.startswith("plantdoc"):
        return "cond" if "Apple" in cat else "ambiguous"
    if ds == "digigreen":
        c = cat.split(":")[0].strip().lower()
        return "cond" if c in {"potato", "tomato", "maize", "corn"} else ("ambiguous" if c in {"chilli", "pepper", "capsicum"} else "crop")
    return "ambiguous"


def category_of(paths):
    man = {}
    for r in csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data/manifest.csv", encoding="utf-8")):
        man[str(PROJECT_ROOT / r["path"])] = r
        man[str(PROJECT_ROOT / r["path"]).replace("/", "\\")] = r
    return np.array([old_unsup_category(man[p]) if p in man else "ambiguous" for p in paths])


class Scores:
    def __init__(self, mid):
        t = np.load(PROJECT_ROOT / "ml/realworld/v4/clip_crop_text.npz")
        self.names, self.group, self.text, self.scale = t["names"], t["group"], t["emb"], float(t["scale"])
        self.ncrop = len(t["crops"])
        assert list(t["crops"]) == CROPS, "crop order differs from the project's crop list"
        self.mid = mid
        d = np.load(E.PROJECT_ROOT / "ml/realworld/features" / f"v3_train__{mid}.npz")
        f = d["feat"].astype(np.float32)
        self.tr = f / np.linalg.norm(f, axis=1, keepdims=True)
        self.tr_y = np.array(get_set("v3_train")["labels"])

    def crop_prob(self, clip_emb, pred):
        z = self.scale * clip_emb @ self.text.T
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        pc = np.zeros((len(p), self.ncrop))
        for g in range(self.ncrop):
            pc[:, g] = p[:, self.group == g].sum(1)
        return pc[np.arange(len(pred)), CLS_CROP[pred]], pc

    def class_sim(self, feat, pred, k=5):
        f = feat.astype(np.float32)
        f = f / np.linalg.norm(f, axis=1, keepdims=True)
        out = np.zeros(len(f))
        for c in np.unique(pred):
            idx = np.where(pred == c)[0]
            ref = self.tr[self.tr_y == c]
            if len(ref) == 0:
                continue
            s = f[idx] @ ref.T
            kk = min(k, s.shape[1])
            out[idx] = np.sort(s, axis=1)[:, -kk:].mean(1)
        return out


def load_all(tag, sc):
    pol = json.load(open(E.REP / f"policy_{tag}.json"))
    mids, temps, tau, view = pol["models"], pol["temperatures"], pol["tau"], pol["view"]
    assert len(mids) == 1, "gates are fitted for single-model policies"
    mid = mids[0]
    data = {}
    for name in ("v3_val_policy", "v3_dev_test", "unsup_dev", "unsup_test", "v4_unsupcrop_dev", "v4_unsupcrop_test", "unrel_dev", "unrel_test"):
        d = E.load(name, mids, view)
        P, conf, pred, st = E.states(d, temps, tau)
        meta = np.load(E.PROJECT_ROOT / "ml/realworld/features" / f"{name}.npz", allow_pickle=True)
        ft = np.load(E.PROJECT_ROOT / "ml/realworld/features" / f"{name}__{mid}.npz")["feat"]
        a, _ = sc.crop_prob(meta["clip_emb"], pred)
        b = sc.class_sim(ft, pred)
        data[name] = dict(y=d["y"], pred=pred, conf=conf, st=st, a=a, b=b, paths=d["paths"], dataset=d["dataset"])
    for nm in ("unsup_dev", "unsup_test"):
        data[nm]["cat"] = category_of(data[nm]["paths"])
    return pol, data


def confirmed(d, da=-1.0, db=-1.0):
    return (d["st"] == "CONFIRMED") & (d["a"] >= da) & (d["b"] >= db)


def fc(d, da, db, mask=None):
    m = np.ones(len(d["st"]), bool) if mask is None else mask
    return float(confirmed(d, da, db)[m].mean()) if m.sum() else 0.0


def fit(data, retention=RETENTION):
    vp = data["v3_val_policy"]
    base_ok = (vp["st"] == "CONFIRMED") & (vp["pred"] == vp["y"])
    n_base = int(base_ok.sum())
    groups = [(data["unsup_dev"], data["unsup_dev"]["cat"] == "crop"), (data["unsup_dev"], data["unsup_dev"]["cat"] == "cond"), (data["v4_unsupcrop_dev"], None), (data["unrel_dev"], None)]
    cands_a = np.unique(np.round(np.quantile(np.concatenate([d["a"][d["st"] == "CONFIRMED"] for d in (vp, data["v4_unsupcrop_dev"], data["unsup_dev"])]), np.linspace(0, 0.98, 50)), 4))
    cands_b = np.unique(np.round(np.quantile(np.concatenate([d["b"][d["st"] == "CONFIRMED"] for d in (vp, data["v4_unsupcrop_dev"], data["unsup_dev"])]), np.linspace(0, 0.98, 50)), 4))
    best = None
    for da in np.concatenate([[-1.0], cands_a]):
        for db in np.concatenate([[-1.0], cands_b]):
            keep = float((confirmed(vp, da, db) & (vp["pred"] == vp["y"])).sum()) / max(n_base, 1)
            if keep < retention:
                continue
            mean_fc = float(np.mean([fc(d, da, db, m) for d, m in groups]))
            if best is None or (mean_fc, -keep) < (best[0], -best[1]):
                best = (mean_fc, keep, float(da), float(db))
    return best, n_base


def report(data, da, db):
    rows = {}

    def sup(name):
        d = data[name]
        n = len(d["y"])
        base, new = d["st"] == "CONFIRMED", confirmed(d, da, db)
        ok = d["pred"] == d["y"]
        return {"n": n, "coverage_before": M.rate(int(base.sum()), n), "coverage_after": M.rate(int(new.sum()), n), "acc_among_confirmed_before": M.rate(int((ok & base).sum()), int(base.sum())),
                "acc_among_confirmed_after": M.rate(int((ok & new).sum()), int(new.sum())), "correct_confirmed_retained": M.rate(int((ok & new).sum()), int((ok & base).sum()))}

    def neg(name, mask=None):
        d = data[name]
        m = np.ones(len(d["st"]), bool) if mask is None else mask
        n = int(m.sum())
        return {"n": n, "false_confirmed_before": M.rate(int((d["st"] == "CONFIRMED")[m].sum()), n), "false_confirmed_after": M.rate(int(confirmed(d, da, db)[m].sum()), n)}
    for nm in ("v3_val_policy", "v3_dev_test"):
        rows[nm] = sup(nm)
    for half in ("dev", "test"):
        d = data[f"unsup_{half}"]
        rows[f"unsup_{half}_unsupported_crop"] = neg(f"unsup_{half}", d["cat"] == "crop")
        rows[f"unsup_{half}_unsupported_condition_of_supported_crop"] = neg(f"unsup_{half}", d["cat"] == "cond")
        rows[f"v4_unsupcrop_{half}"] = neg(f"v4_unsupcrop_{half}")
        rows[f"unrel_{half}"] = neg(f"unrel_{half}")
    return rows


def fmt(r):
    return f"{100 * r['rate']:.1f}% ({r['k']}/{r['n']})" if r["n"] else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--retention", type=float, default=RETENTION)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pol0 = json.load(open(E.REP / f"policy_{args.tag}.json"))
    sc = Scores(pol0["models"][0])
    pol, data = load_all(args.tag, sc)
    # discrimination of the two scores on the independent crop set (DEV half only for fitting-related AUROC; test half reported separately)
    from sklearn.metrics import roc_auc_score
    aur = {}
    vp = data["v3_val_policy"]
    for half in ("dev", "test"):
        neg = data[f"v4_unsupcrop_{half}"]
        for key in ("a", "b", "conf"):
            aur[f"AUROC_{key}_supported_val_policy_vs_v4_unsupcrop_{half}"] = float(roc_auc_score(np.r_[np.ones(len(vp[key])), np.zeros(len(neg[key]))], np.r_[vp[key], neg[key]]))
    best, n_base = fit(data, args.retention)
    mean_fc, keep, da, db = best
    print(f"[{args.tag}] fitted on DEV data: delta_a={da:.4f} delta_b={db:.4f}; val_policy correct-confirmed retained {100 * keep:.1f}% of {n_base}; mean dev false-CONFIRMED {100 * mean_fc:.2f}%")
    rep = report(data, da, db)
    gp = {"tag": args.tag, "delta_a_crop_agreement": da, "delta_b_class_similarity": db, "retention_requirement": args.retention, "fit_sets": ["v3_val_policy", "unsup_dev", "v4_unsupcrop_dev", "unrel_dev"],
          "tau_unchanged": pol["tau"], "policy_sha256": E.sha(E.REP / f"policy_{args.tag}.json"), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(gp, open(OUT / f"gate_policy_{args.tag}.json", "w"), indent=1)
    json.dump({"gate_policy": gp, "auroc": aur, "results": rep}, open(OUT / f"gates_{args.tag}.json", "w"), indent=1, default=float)
    for k, v in aur.items():
        print(f"  {k}: {v:.3f}")
    print(f"{'set':62s} {'before':>22s} {'after':>22s}")
    for k, v in rep.items():
        if "false_confirmed_before" in v:
            print(f"{k:62s} {fmt(v['false_confirmed_before']):>22s} {fmt(v['false_confirmed_after']):>22s}   (false CONFIRMED; n={v['n']})")
        else:
            print(f"{k:62s} coverage {fmt(v['coverage_before'])} -> {fmt(v['coverage_after'])}; acc among confirmed {fmt(v['acc_among_confirmed_before'])} -> {fmt(v['acc_among_confirmed_after'])}; correct-confirmed retained {fmt(v['correct_confirmed_retained'])}")


if __name__ == "__main__":
    main()
