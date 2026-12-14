"""
decision.py
-----------
The ONE place where the image-validation outcome is decided. The offline evaluation (ml/ood/evaluate_ood.py) and the runtime
service (backend/services/validation_service.py) both call `decide`, so the error rates reported in docs/TESTING_REPORT.md are
the error rates of the rules the application actually applies.

Order of checks (first failure wins):
  1. LOW_QUALITY_IMAGE      resolution / sharpness checks failed (thresholds from ml/ood/quality_study.py)
  2. NON_PLANT_IMAGE        zero-shot plant-presence score below its threshold (CLIP, ml/ood/plant_presence.py)
  3. UNSUPPORTED_CROP /     the classifier's OOD score is below its threshold: the image is not close to the PlantVillage-style
     OUT_OF_DISTRIBUTION    training distribution. UNSUPPORTED_CROP when the image still looks like a leaf (leaf score above its
                            threshold), otherwise OUT_OF_DISTRIBUTION (a plant but not a leaf close-up, or something unfamiliar)
  4. UNCERTAIN_PREDICTION   in-distribution, but the temperature-calibrated top-1 probability is below its threshold
  5. HEALTHY_PREDICTION / SUPPORTED_PREDICTION   accepted; healthy vs disease class
VALIDATION_ERROR (unreadable file) is produced earlier, by the upload validation, and never reaches this function.

IMPORTANT distinctions (also in the docs/UI):
  * classification confidence = the model's softmax score for its predicted class (given that the image IS a supported leaf);
  * OOD detection             = whether the image resembles the training distribution at all -- a SEPARATE signal;
  * disease severity          = how much of the plant is affected -- not measured by anything in this system.
The OOD detector reduces, but does not eliminate, the risk of confident predictions on unrelated images.
"""

SUPPORTED_PREDICTION = "SUPPORTED_PREDICTION"
HEALTHY_PREDICTION = "HEALTHY_PREDICTION"
LOW_QUALITY_IMAGE = "LOW_QUALITY_IMAGE"
NON_PLANT_IMAGE = "NON_PLANT_IMAGE"
UNSUPPORTED_CROP = "UNSUPPORTED_CROP"
OUT_OF_DISTRIBUTION = "OUT_OF_DISTRIBUTION"
UNCERTAIN_PREDICTION = "UNCERTAIN_PREDICTION"
VALIDATION_ERROR = "VALIDATION_ERROR"

ALL_STATES = (SUPPORTED_PREDICTION, HEALTHY_PREDICTION, LOW_QUALITY_IMAGE, NON_PLANT_IMAGE, UNSUPPORTED_CROP,
              OUT_OF_DISTRIBUTION, UNCERTAIN_PREDICTION, VALIDATION_ERROR)
ACCEPTED_STATES = (SUPPORTED_PREDICTION, HEALTHY_PREDICTION)


def decide(*, quality_failures, plant_prob, leaf_prob, ood_score, calibrated_confidence, predicted_healthy, thresholds):
    """
    quality_failures      list of failed quality checks (empty = passed)
    plant_prob/leaf_prob  CLIP scores in [0, 1], or None when the plant-presence detector is unavailable (that check is then skipped)
    ood_score             classifier-based OOD score (higher = more in-distribution), or None when no detector is fitted
    calibrated_confidence temperature-scaled top-1 probability
    thresholds            dict with keys plant_prob, leaf_prob, ood, confidence
    Returns (state, reason_code).
    """
    if quality_failures:
        return LOW_QUALITY_IMAGE, "quality:" + ",".join(quality_failures)
    if plant_prob is not None and plant_prob < thresholds["plant_prob"]:
        return NON_PLANT_IMAGE, "plant_prob_below_threshold"
    if ood_score is not None and ood_score < thresholds["ood"]:
        if leaf_prob is not None and leaf_prob >= thresholds["leaf_prob"]:
            return UNSUPPORTED_CROP, "ood_score_below_threshold_but_leaf_like"
        return OUT_OF_DISTRIBUTION, "ood_score_below_threshold"
    if calibrated_confidence < thresholds["confidence"]:
        return UNCERTAIN_PREDICTION, "calibrated_confidence_below_threshold"
    return (HEALTHY_PREDICTION if predicted_healthy else SUPPORTED_PREDICTION), "accepted"
