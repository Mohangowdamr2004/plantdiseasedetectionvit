"""
detection.py
-------------
Thin orchestrator that ties the three pipeline stages together:

    preprocessing.load_and_validate_image()    -> validated PIL image
    model_inference.predict()                  -> label + confidence + heatmap
    recommendation_engine.get_recommendation() -> remedy/cause/prevention text

app.py only ever calls detect_plant_diseases() from this file, exactly
as it did before this refactor — the public function name and return
shape are unchanged on purpose, so nothing in app.py had to change to
pick up the new preprocessing/model_inference/recommendation_engine
split (the only new field is "heatmap_base64" on each result).
"""

import logging
import os
import sys
import uuid

# Ensure the logs directory exists before basicConfig's FileHandler
# below tries to open logs/app.log, otherwise this raises
# FileNotFoundError on a fresh checkout.
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/app.log"),
        logging.StreamHandler(sys.stdout),
    ],
)

from preprocessing import load_and_validate_image, ImageValidationError
from model_inference import predict
from recommendation_engine import get_recommendation, normalize_label

logger = logging.getLogger(__name__)

# The team's own fine-tuned checkpoint (models/trained_model/, see
# train_plant_classifier.py and model_inference.MODEL_NAME) was trained
# on exactly these 14 crops -- all 36 of its output classes use the
# "Crop___Disease" naming, with no unrelated categories mixed in (the
# old public checkpoint's 6 tea-leaf classes are gone entirely, since
# they were never trained on). _is_supported_crop_label() below is
# kept as a defensive check rather than removed outright -- harmless
# for this checkpoint (always true), but it stops a future checkpoint
# swap from silently reintroducing out-of-scope labels.
SUPPORTED_CROPS = [
    "Apple", "Blueberry", "Cherry", "Corn (Maize)", "Grape", "Orange",
    "Peach", "Pepper (Bell)", "Potato", "Raspberry", "Soybean",
    "Squash", "Strawberry", "Tomato",
]

# Calibrated against models/trained_model/training_report.json:
# validation-set confidence on CORRECT predictions ranged from 51.4% to
# 99.9% (mean 99.9%), while a genuinely off-topic photo (not a plant at
# all) scored ~9% in manual testing -- 50% sits just below the observed
# correct-prediction floor, comfortably above the off-topic case.
#
# LIMITATION (measured, not hypothetical): this threshold only catches
# inputs the model is genuinely UNSURE about. It does NOT catch a
# photo that IS one of the 14 supported crops but gets confidently
# misclassified -- e.g. a real outdoor photo of a healthy grape leaf
# (static/media/photos/Welcome-bg.png) was scored 96% confidence for
# "Grape___Black_rot" during verification. That's a genuine accuracy
# gap between PlantVillage's lab-style photos (uniform background,
# controlled lighting -- what MP_dataset's 450-per-class sample looks
# like) and real-world photos, not something a confidence threshold
# can fix.
CONFIDENCE_THRESHOLD = 50.0  # percent


def _is_supported_crop_label(raw_label: str) -> bool:
    """
    Every one of the fine-tuned checkpoint's 36 labels uses the
    PlantVillage "Crop___Disease" naming (e.g. "Apple___Cedar_apple_rust"),
    since MP_dataset itself is organized that way -- this just checks
    for the "___" separator rather than hardcoding all 36 raw label
    strings here, so it keeps working unchanged if the class list
    changes in a future retrain.
    """
    return "___" in raw_label


def detect_plant_diseases(image_path: str, lang: str = "en", unique_id: str = None):
    """
    Full pipeline for one image.

    `unique_id` names the heatmap/affected-region files this run saves
    under static/generated/ (see model_inference.predict() and
    vit_explainability.py) -- app.py already mints a UUID per upload
    for the temp file, so it's reused here rather than generating a
    second one, keeping one identifier per request. If not supplied
    (e.g. a direct/test call), a fresh one is generated so this still
    works standalone.

    Returns a list containing a single result dict (kept as a list for
    backward compatibility with the existing /detect route and
    frontend, which already expect results[0]), or a dict with an
    "error" key if anything failed along the way -- including when the
    photo doesn't confidently match one of our supported crops.
    """
    if unique_id is None:
        unique_id = uuid.uuid4().hex

    try:
        image = load_and_validate_image(image_path)
    except ImageValidationError as e:
        logger.warning(f"Image validation failed: {e}")
        return {"error": str(e)}

    try:
        result = predict(image, unique_id=unique_id)
    except Exception as e:
        logger.error(f"Error during model inference: {e}")
        return {"error": "An error occurred during detection."}

    if not _is_supported_crop_label(result["label"]) or result["confidence"] < CONFIDENCE_THRESHOLD:
        logger.info(
            f"Rejected out-of-scope prediction: {result['label']} ({result['confidence']:.2f}%)"
        )
        return {
            "error": (
                "We couldn't confidently match this photo to one of the crops we support. "
                f"Supported crops: {', '.join(SUPPORTED_CROPS)}. "
                "Please upload a clear, well-lit photo of a single leaf from one of these plants."
            )
        }

    recommendation = get_recommendation(result["label"], lang)

    enhanced_result = {
        "label": normalize_label(result["label"]),
        # Raw "Crop___Disease" label, unmodified, alongside the display
        # label above -- added ONLY so rag_engine.py (a downstream,
        # display/explanation-only consumer) can look up the exact
        # knowledge_base document without guessing it back out of the
        # human-readable label. Does not change what's predicted, the
        # confidence value, or the existing "label" field's format --
        # every existing caller of this dict is unaffected.
        "raw_label": result["label"],
        "confidence": f"{result['confidence']:.2f}%",
        "description": recommendation["description"],
        "cause": recommendation["cause"],
        "treatment": recommendation["treatment"],
        "prevention": recommendation["prevention"],
        "heatmap_base64": result["heatmap_base64"],
        # URL path under static/generated/, e.g. for a server-rendered
        # page that wants <img src="..."> instead of a data: URI, or
        # None if heatmap generation failed (see model_inference.predict()) --
        # heatmap_base64 above still works either way.
        "heatmap_path": result.get("heatmap_path"),
        # list of {region_base64, bbox, confidence, image_path} dicts,
        # most-attended first, or None if
        # vit_explainability.extract_affected_region() couldn't find a
        # region with genuine attention-map support -- the frontend
        # shows "Affected region could not be localized reliably." in
        # that case rather than fabricating one.
        "affected_regions": result.get("affected_regions"),
    }

    logger.info(f"Detection complete: {enhanced_result['label']} ({enhanced_result['confidence']})")
    return [enhanced_result]
