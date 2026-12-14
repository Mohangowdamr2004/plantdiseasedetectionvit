"""
analysis_core.py
----------------
Pure functions of the image-aware verification pipeline, shared by the offline evaluation (ml/field/tune_policy.py, evaluate_field.py) and the
backend (backend/services/analysis_service.py) so the measured error rates are those of the rules the application applies.

Evidence channels (none of them modifies any model weight, none changes the predicted label):
  1. MODEL AGREEMENT      how many of the three trained classifiers (ViT-B/16, MobileNetV2, custom CNN) predict the same class as the candidate
  2. VISUAL REFERENCE     the k nearest dataset-labelled reference photographs (CLIP image embeddings in a local vector database) and the similarity-weighted
                          share of them carrying the candidate's label (and the candidate's crop)
  3. KNOWLEDGE-BASE       text-embedding retrieval over the knowledge base: is verbatim evidence (symptoms, treatment, ...) available for the candidate?
  4. CALIBRATED SCORE     temperature-scaled probability of the candidate

The CANDIDATE is the prediction of the designated primary model (chosen on development data). Retrieval is used ONLY to verify it: a retrieved label never
replaces the model's prediction. Disagreement between channels yields UNCERTAIN, with the disagreeing models / evidence listed.
"""

import numpy as np

CONFIRMED, UNCERTAIN, REJECTED = "CONFIRMED", "UNCERTAIN", "REJECTED"


def knn_votes(query_emb, ref_emb, ref_labels, n_classes, k=10):
    """
    query_emb [N, D], ref_emb [M, D] (both L2-normalised), ref_labels [M] int class indices.
    Returns (votes [N, n_classes] = cosine-weighted share of the top-k neighbours per class (rows sum to 1), top_sim [N, k], top_idx [N, k]).
    """
    sim = query_emb @ ref_emb.T
    k = min(k, sim.shape[1])
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    rows = np.arange(len(sim))[:, None]
    s = sim[rows, idx]
    order = np.argsort(-s, axis=1)
    idx, s = idx[rows, order], s[rows, order]
    votes = np.zeros((len(sim), n_classes))
    w = np.maximum(s, 0)
    for j in range(k):
        np.add.at(votes, (np.arange(len(sim)), ref_labels[idx[:, j]]), w[:, j])
    tot = votes.sum(1, keepdims=True)
    return votes / np.maximum(tot, 1e-9), s, idx


def crop_share(votes, cls_to_crop, n_crops):
    out = np.zeros((len(votes), n_crops))
    for c in range(votes.shape[1]):
        out[:, cls_to_crop[c]] += votes[:, c]
    return out


def agreement(top1s, candidate):
    """top1s [n_models, N] predicted class per model; candidate [N]. Returns (#models agreeing with the candidate, boolean agree matrix [n_models, N])."""
    agree = top1s == candidate[None, :]
    return agree.sum(0), agree


def verify(*, n_agree, visual_share, calibrated_conf, thresholds):
    """
    Returns (confirmed: bool, reasons: list[str]) for an image that already passed validation. CONFIRMED requires all three channels:
      n_agree >= thresholds['min_agree'], visual_share >= thresholds['min_visual_share'], calibrated_conf >= thresholds['min_confidence'].
    """
    reasons = []
    if n_agree < thresholds["min_agree"]:
        reasons.append("model_disagreement")
    if visual_share < thresholds["min_visual_share"]:
        reasons.append("visual_references_do_not_support")
    if calibrated_conf < thresholds["min_confidence"]:
        reasons.append("low_calibrated_confidence")
    return (not reasons), reasons


def verify_tiered(*, lab_like, n_agree, visual_share, calibrated_conf, cfg):
    """
    Two-tier verification (thresholds chosen on development data, ml/field/tune_policy.py).
      lab-like image   -> cfg['verify_lab'] rule
      other (field) image -> cfg['verify_field'] rule, but ONLY if that tier is enabled, i.e. its precision target was reached on development data;
                             otherwise the image can never be CONFIRMED ("field_photographs_not_verifiable").
    Returns (confirmed, reasons).
    """
    if lab_like:
        return verify(n_agree=n_agree, visual_share=visual_share, calibrated_conf=calibrated_conf, thresholds=cfg["verify_lab"])
    rule = cfg["verify_field"]
    if not rule.get("enabled", False):
        return False, ["field_photographs_not_verifiable"]
    return verify(n_agree=n_agree, visual_share=visual_share, calibrated_conf=calibrated_conf, thresholds=rule)


def decide_state(*, quality_failures, plant_prob, leaf_prob, domain_score, lab_sim, n_agree, visual_share, calibrated_conf, predicted_healthy, cfg, plant_threshold, leaf_threshold):
    """
    The complete decision of the image-aware pipeline (the backend and ml/field/evaluate_field.py both call this function). First failure wins:
      LOW_QUALITY_IMAGE -> NON_PLANT_IMAGE -> UNSUPPORTED_CROP / OUT_OF_DISTRIBUTION (visual-reference similarity below the domain threshold; UNSUPPORTED_CROP when
      the image still looks like a leaf) -> two-tier verification -> CONFIRMED (SUPPORTED_PREDICTION / HEALTHY_PREDICTION) or UNCERTAIN_PREDICTION.
    Returns (status, state, reasons).
    """
    if quality_failures:
        return REJECTED, "LOW_QUALITY_IMAGE", ["quality:" + ",".join(quality_failures)]
    if plant_prob < plant_threshold:
        return REJECTED, "NON_PLANT_IMAGE", ["plant_score_below_threshold"]
    if domain_score < cfg["domain"]["threshold"]:
        return REJECTED, ("UNSUPPORTED_CROP" if leaf_prob >= leaf_threshold else "OUT_OF_DISTRIBUTION"), ["not_similar_enough_to_the_reference_photographs"]
    ok, reasons = verify_tiered(lab_like=bool(lab_sim >= cfg["lab_like"]["threshold"]), n_agree=int(n_agree), visual_share=float(visual_share), calibrated_conf=float(calibrated_conf), cfg=cfg)
    if ok:
        return CONFIRMED, ("HEALTHY_PREDICTION" if predicted_healthy else "SUPPORTED_PREDICTION"), []
    return UNCERTAIN, "UNCERTAIN_PREDICTION", reasons
