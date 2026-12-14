"""
retrieval.py  (Phase 4)
-----------------------
Independent evaluation of VISUAL retrieval (reference-photograph search) over the cached embeddings -- no classifier decision is involved:

  embedding spaces   clip (CLIP ViT-B/32 image embedding) | vit_v1 / vit_rw_v2 penultimate embedding | concatenations (each part L2-normalised)
  reference indexes  lab         PlantVillage reference photographs only (30 per class)  = the laboratory part of the original index
                     lab+rw      + real-world TRAIN photographs (ml/realworld/data/splits.csv, group-disjoint from the test set)
  queries            rw_test photographs (never in any index)
  filters            none | oracle crop (upper bound, uses the true crop) | predicted crop (uses the ensemble classifier's crop, realistic)
Measures: top-1 label accuracy, k-nearest weighted-vote accuracy (k = 5, 10), precision@5, hit@5 (the true label appears in the 5 nearest), MRR@10 (first true-label
rank), crop-level top-1 accuracy; and "healthy vs diseased" reference comparison: within the (predicted) crop, is the nearest healthy or the nearest diseased reference closer?
    python -m ml.realworld.retrieval --models vit_v1 vit_rw_v2 --tag compare
"""
import argparse
import json

import numpy as np

from ml.realworld import metrics as M
from ml.realworld.evaluate_models import CLASSES, CLS_CROP, CROPS, NC, REPORTS, feats, meta

HEALTHY = np.array([c.endswith("___healthy") for c in CLASSES])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def embed(set_name, space):
    parts = []
    for tok in space.split("+"):
        parts.append(unit(meta(set_name)["clip_emb"]) if tok == "clip" else unit(feats(set_name, tok)["feat"]))
    return unit(np.concatenate(parts, 1)) if len(parts) > 1 else parts[0]


def topk(q, R, k, allow=None):
    """cosine top-k of every query among references; allow [Nq, Nref] bool mask optional. Returns (idx [Nq,k], sim [Nq,k])."""
    sim = q @ R.T
    if allow is not None:
        sim = np.where(allow, sim, -2.0)
    k = min(k, sim.shape[1])
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    rows = np.arange(len(sim))[:, None]
    order = np.argsort(-sim[rows, idx], axis=1)
    idx = idx[rows, order]
    return idx, sim[rows, idx]


def evaluate(q, y, R, ry, k=10, allow=None):
    idx, sim = topk(q, R, k, allow)
    lab = ry[idx]
    ok = sim > -1.5
    n = len(y)
    out = {"top1_label_accuracy": M.rate(((lab[:, 0] == y) & ok[:, 0]).sum(), n)}
    for kk in (5, 10):
        votes = np.zeros((n, NC))
        w = np.maximum(sim[:, :kk], 0) * ok[:, :kk]
        for j in range(kk):
            np.add.at(votes, (np.arange(n), lab[:, j]), w[:, j])
        out[f"knn{kk}_vote_accuracy"] = M.rate((votes.argmax(1) == y).sum(), n)
    out["precision_at_5"] = float((((lab[:, :5] == y[:, None]) & ok[:, :5]).sum(1) / 5).mean())
    out["hit_at_5"] = M.rate((((lab[:, :5] == y[:, None]) & ok[:, :5]).any(1)).sum(), n)
    first = np.where(((lab == y[:, None]) & ok).any(1), ((lab == y[:, None]) & ok).argmax(1) + 1, 0)
    out["mrr_at_10"] = float(np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0).mean())
    out["crop_level_top1_accuracy"] = M.rate(((CLS_CROP[lab[:, 0]] == CLS_CROP[y]) & ok[:, 0]).sum(), n)
    return out


def healthy_vs_diseased(q, y, R, ry, crop_of_query):
    """Within the given crop, compare the nearest HEALTHY reference with the nearest DISEASED reference; correct if the closer group matches the truth."""
    sim = q @ R.T
    same = CLS_CROP[ry][None, :] == crop_of_query[:, None]
    h = np.where(same & HEALTHY[ry][None, :], sim, -2).max(1)
    d = np.where(same & ~HEALTHY[ry][None, :], sim, -2).max(1)
    valid = (h > -1.5) & (d > -1.5)
    pred_healthy = h > d
    true_healthy = HEALTHY[y]
    return M.rate(((pred_healthy == true_healthy) & valid).sum(), int(valid.sum())), int(valid.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["vit_v1", "vit_rw_v2"])
    ap.add_argument("--ensemble", nargs="+", default=None, help="model ids whose averaged probabilities give the PREDICTED crop")
    ap.add_argument("--tag", default="compare")
    args = ap.parse_args()
    spaces = ["clip"] + [m for m in args.models] + [f"clip+{m}" for m in args.models]
    yq = meta("rw_test")["labels"].astype(int)
    pred_crop = None
    if args.ensemble:
        from scipy.special import softmax
        p = np.mean([softmax(feats("rw_test", m)["logits"], 1) for m in args.ensemble], axis=0)
        cp = np.zeros((len(p), len(CROPS)))
        for c in range(NC):
            cp[:, CLS_CROP[c]] += p[:, c]
        pred_crop = cp.argmax(1)
    res = {}
    for space in spaces:
        # spaces that name a model need that model's features on every set
        q = embed("rw_test", space)
        for index in ("lab", "lab+rw"):
            sets = ["pv_ref"] + (["rw_train"] if index == "lab+rw" else [])
            R = np.concatenate([embed(s, space) for s in sets])
            ry = np.concatenate([meta(s)["labels"].astype(int) for s in sets])
            r = {"n_reference_images": int(len(ry)), "no_filter": evaluate(q, yq, R, ry)}
            r["oracle_crop_filter"] = evaluate(q, yq, R, ry, allow=CLS_CROP[ry][None, :] == CLS_CROP[yq][:, None])
            if pred_crop is not None:
                r["predicted_crop_filter"] = evaluate(q, yq, R, ry, allow=CLS_CROP[ry][None, :] == pred_crop[:, None])
                hv, nv = healthy_vs_diseased(q, yq, R, ry, pred_crop)
                r["healthy_vs_diseased_with_predicted_crop"] = {"accuracy": hv, "n": nv}
            res[f"{space} | {index}"] = r
            f = r.get("predicted_crop_filter", r["no_filter"])
            print(f"{space:22s} {index:7s} refs {len(ry):5d} | no filter: top1 {100 * r['no_filter']['top1_label_accuracy']['rate']:.1f}% knn5 {100 * r['no_filter']['knn5_vote_accuracy']['rate']:.1f}% "
                  f"P@5 {100 * r['no_filter']['precision_at_5']:.1f}% | pred-crop filter knn5 {100 * f['knn5_vote_accuracy']['rate']:.1f}%")
    (REPORTS / f"retrieval_{args.tag}.json").write_text(json.dumps({"queries": "rw_test", "n_queries": int(len(yq)), "results": res}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
