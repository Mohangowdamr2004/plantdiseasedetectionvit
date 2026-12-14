"""
policy.py  (Phase 5)
--------------------
The verification policy of the real-world profile ("rw_v2"). ONE implementation shared by the offline evaluation and the Flask backend, so measured error rates are
those of the rules the application applies.

  candidate   the ensemble of the three calibrated classifiers (soft vote over temperature-scaled softmax); `decode` = flat | crop_first
  evidence    (1) model agreement  (2) calibrated confidence / margin / entropy  (3) crop consensus  (4) visual-reference evidence from the k nearest reference photographs
              (weighted vote for the candidate label and crop, nearest-reference label, similarity)  (5) image quality / plant presence
  verifier    a logistic-regression STACKER over those evidence features, fitted on `rw_val_policy` (+ unsupported development images as negatives); the confirmation
              threshold is chosen on OUT-OF-FOLD validation scores only: the largest coverage whose precision is >= the stated target. The test set is never used.
  two tiers   laboratory-like photographs keep the laboratory rule of the original system (3/3 models agree, >= 90 % of references agree, calibrated score >= 0.99);
              every other photograph needs the stacker score. A class without any real-world training photograph can never be confirmed from a real-world photograph.

Retrieval is used as EVIDENCE: a retrieved label never replaces the classifier's candidate.
"""
import numpy as np
from scipy.special import softmax

FEATURE_NAMES = ["logit_ens_conf", "ens_margin", "agree_frac", "min_model_conf", "crop_consensus_frac", "entropy_norm", "vis_share", "vis_crop_share", "vis_top1_is_cand",
                 "vis_top1_sim", "vis_cand_best_sim", "log_sharpness", "log_min_side", "plant_prob"]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def ensemble(logits_by_model, temps, weights=None):
    """logits_by_model: list of [N, C] arrays -> (per-model calibrated probs [M, N, C], ensemble probs [N, C])."""
    P = np.stack([softmax(l / t, axis=1) for l, t in zip(logits_by_model, temps)])
    w = np.ones(len(P)) / len(P) if weights is None else np.asarray(weights) / np.sum(weights)
    return P, np.tensordot(w, P, axes=1)


def decode(p, cls_crop, mode="flat"):
    if mode == "flat":
        return p.argmax(1)
    n_crops = int(cls_crop.max()) + 1
    cp = np.zeros((len(p), n_crops))
    for c in range(p.shape[1]):
        cp[:, cls_crop[c]] += p[:, c]
    cr = cp.argmax(1)
    return np.where(cls_crop[None, :] == cr[:, None], p, -1).argmax(1)


def knn_arrays(q, R, ry, k=10):
    """q [N, D], R [M, D] (L2-normalised) -> (labels [N, k], sims [N, k]) sorted by similarity."""
    sim = q @ R.T
    k = min(k, sim.shape[1])
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    rows = np.arange(len(sim))[:, None]
    s = sim[rows, idx]
    order = np.argsort(-s, axis=1)
    idx, s = idx[rows, order], s[rows, order]
    return ry[idx], s


def stack_features(P, ens, cand, knn_labels, knn_sims, cls_crop, quality, plant_prob):
    """All inputs are batch arrays. P [M, N, C]; ens [N, C]; cand [N]; knn_labels / knn_sims [N, k]; quality [N, 3] = (min_side, sharpness, brightness); plant_prob [N]."""
    n = len(cand)
    rows = np.arange(n)
    srt = np.sort(ens, axis=1)
    conf = ens[rows, cand]
    top1 = P.argmax(2)                                                   # [M, N]
    agree = (top1 == cand[None, :]).mean(0)
    min_conf = P[:, rows, cand].min(0)
    ncrop = int(cls_crop.max()) + 1
    cp = np.zeros((P.shape[0], n, ncrop))
    for c in range(P.shape[2]):
        cp[:, :, cls_crop[c]] += P[:, :, c]
    crop_consensus = (cp.argmax(2) == cls_crop[cand][None, :]).mean(0)
    ent = -(ens * np.log(np.maximum(ens, 1e-12))).sum(1) / np.log(ens.shape[1])
    w = np.maximum(knn_sims, 0)
    tot = np.maximum(w.sum(1), 1e-9)
    vis_share = ((knn_labels == cand[:, None]) * w).sum(1) / tot
    vis_crop = ((cls_crop[knn_labels] == cls_crop[cand][:, None]) * w).sum(1) / tot
    top1_is = (knn_labels[:, 0] == cand).astype(float)
    cand_best = np.where(knn_labels == cand[:, None], knn_sims, 0).max(1)
    return np.stack([_logit(conf), conf - srt[:, -2], agree, min_conf, crop_consensus, ent, vis_share, vis_crop, top1_is, knn_sims[:, 0], cand_best,
                     np.log1p(quality[:, 1]), np.log(np.maximum(quality[:, 0], 1)), plant_prob], axis=1)


def wilson_lb(k, n, z=1.96):
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    return float((p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d)


def choose_threshold(score, correct, supported, target, min_confirmed, neg_cap=None, neg_scores=None):
    """Largest-coverage threshold on OUT-OF-FOLD scores such that precision among confirmed SUPPORTED images >= target (n >= min_confirmed).
    `score`/`correct`/`supported` describe supported validation images (correct = candidate right); neg_scores are scores of unsupported development images, whose
    confirmed share must stay <= neg_cap. Returns dict or None."""
    best = None
    for th in np.unique(np.round(score, 5))[::-1]:
        m = score >= th
        n = int(m.sum())
        if n < min_confirmed:
            continue
        prec = correct[m].mean()
        neg = float((neg_scores >= th).mean()) if neg_scores is not None and len(neg_scores) else 0.0
        if prec >= target and (neg_cap is None or neg <= neg_cap):
            best = {"threshold": float(th), "n_confirmed": n, "precision": float(prec), "wilson_lb": wilson_lb(int(correct[m].sum()), n), "coverage": n / len(score), "neg_confirmed_rate": neg}
    return best


# ----------------------------------------------------------------------------------------------------------------------------------- single-image decision (backend)
def stacker_score(cfg, x):
    """x [N, F] stack features -> probability that the candidate is correct and supported (the stacker of cfg['stacker'])."""
    s = cfg["stacker"]
    z = (np.asarray(x) - np.asarray(s["mean"])) / np.asarray(s["scale"])
    return 1.0 / (1.0 + np.exp(-(z @ np.asarray(s["coef"]) + s["intercept"])))


def decide_rw(*, quality, plant_prob, domain_sim, lab_sim, n_agree, n_models, ens_conf, vis_share, stack_x, cand_label, cfg):
    """
    The complete decision of the real-world profile for ONE image (first failure wins):
      LOW_QUALITY_IMAGE -> NON_PLANT_IMAGE -> OUT_OF_DISTRIBUTION (similarity to the reference index below the gate) -> verification -> CONFIRMED | UNCERTAIN.
    `quality` = (min_side, sharpness, brightness). Returns (status, state, reasons, score).
    """
    g = cfg["gates"]
    qf = [n for n, bad in (("low_resolution", quality[0] < g["min_side"]), ("blurry", quality[1] < g["min_sharpness"]), ("too_dark", quality[2] < g["min_brightness"])) if bad]
    if qf:
        return "REJECTED", "LOW_QUALITY_IMAGE", ["quality:" + ",".join(qf)], None
    if plant_prob < g["plant_prob"]:
        return "REJECTED", "NON_PLANT_IMAGE", ["plant_score_below_threshold"], None
    if domain_sim < g["domain_similarity"]:
        return "REJECTED", "OUT_OF_DISTRIBUTION", ["not_similar_enough_to_the_reference_photographs"], None
    score = float(stacker_score(cfg, np.asarray(stack_x)[None, :])[0])
    healthy = cand_label.endswith("___healthy")
    lab_ok = lab_sim >= g["lab_like"] and n_agree == n_models and vis_share >= cfg["verify_lab"]["min_visual_share"] and ens_conf >= cfg["verify_lab"]["min_confidence"]
    confirmable = cand_label in set(cfg["confirmable_classes"])
    field_ok = cfg["stacker"]["enabled"] and score >= cfg["stacker"]["threshold"] and confirmable
    if lab_ok or field_ok:
        return "CONFIRMED", ("HEALTHY_PREDICTION" if healthy else "SUPPORTED_PREDICTION"), [], score
    reasons = []
    if n_agree < n_models:
        reasons.append("model_disagreement")
    if vis_share < 0.5:
        reasons.append("visual_references_do_not_support")
    if ens_conf < 0.7:
        reasons.append("low_calibrated_confidence")
    if not confirmable:
        reasons.append("class_not_confirmable_from_real_world_photographs")
    if not reasons:
        reasons.append("verification_score_below_threshold")
    return "UNCERTAIN", "UNCERTAIN_PREDICTION", reasons, score
