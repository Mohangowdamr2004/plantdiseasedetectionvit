"""POST /api/disease/predict"""

import logging

from flask import Blueprint, current_app, g, request
from werkzeug.utils import secure_filename

from backend.utils.image_utils import ImageValidationError, load_validated_image
from ml.ood.decision import VALIDATION_ERROR
from backend.utils.responses import error, ok

bp = Blueprint("disease", __name__)
logger = logging.getLogger(__name__)


def _truthy(value, default=False):
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


@bp.post("/api/disease/predict")
def predict():
    svc = current_app.extensions["plantify"]
    registry = svc["registry"]

    model_key = (request.form.get("model") or request.args.get("model") or registry.default_key).strip().lower()
    # accept a few friendly aliases
    model_key = {"mobilenet": "mobilenetv2", "mobilenet_v2": "mobilenetv2", "vit-b/16": "vit", "vit_b16": "vit"}.get(model_key, model_key)
    if model_key not in registry.specs:
        return error("unknown_model", f"Unknown model '{model_key}'.", 400,
                     {"available_keys": sorted(registry.specs)})

    try:
        image = load_validated_image(request.files.get("image"), current_app.config)
    except ImageValidationError as exc:
        guidance = svc["guidance"].for_state(VALIDATION_ERROR, None) if svc.get("guidance") else None
        return error(exc.code, exc.message, 400, {"state": VALIDATION_ERROR, "guidance": guidance})

    explain = _truthy(request.form.get("explain") or request.args.get("explain"))
    try:
        result = svc["predictor"].predict(image, model_key, explain=explain)
    except FileNotFoundError:
        return error("model_unavailable",
                     f"Model '{model_key}' has no trained checkpoint yet, so it cannot be used.", 503,
                     {"model": registry.describe(model_key)})
    except Exception as exc:  # noqa: BLE001
        logger.exception("prediction failed for model %s", model_key)
        return error("model_error", f"Model '{model_key}' could not be loaded or run ({type(exc).__name__}).", 503)

    client_id = request.headers.get("X-Client-Id", "")
    saved = False
    result["saved_prediction_id"] = None
    acct = current_app.extensions.get("plantify_auth")
    if g.get("user") is not None and acct and result.get("prediction") and _truthy(request.form.get("save_history"), True):
        # signed-in user: the prediction goes to THEIR history (as a single-model result, never as a confirmed one); the anonymous table is not used
        try:
            keep = _truthy(request.form.get("retain_image")) and acct.users.retains_images(g.user["id"])
            result["saved_prediction_id"] = acct.data.save_single_model_prediction(g.user["id"], result, secure_filename(getattr(request.files.get("image"), "filename", "") or "") or None, image if keep else None)
            result["history_saved"], result["image_retained"] = True, bool(keep)
            acct.activity.record(g.user["id"], "prediction_completed", {"tier": "SINGLE_MODEL", "crop": result["prediction"].get("plant")})
        except Exception:  # noqa: BLE001
            logger.exception("could not save the prediction to the user's history")
            result["history_saved"] = False
        result["quality_advice"] = svc["quality"].analyse(image)
        result["disease_info"] = svc["disease_links"].for_label((result.get("prediction") or {}).get("raw_label"))
        return ok(result)
    # only confirmed (validated) predictions are stored: a rejected / uncertain image has no prediction to save
    if result.get("prediction") and _truthy(request.form.get("save_history"), True) and svc["history"].valid_client_id(client_id):
        # only a sanitised base name is stored (never a client-supplied path)
        safe_name = secure_filename(getattr(request.files.get("image"), "filename", "") or "")
        svc["history"].add(client_id, result, safe_name)
        saved = True
    result["history_saved"] = saved
    result["quality_advice"] = svc["quality"].analyse(image)      # V6: what is wrong with the photograph and how to improve it (never changes the result)
    result["disease_info"] = svc["disease_links"].for_label((result.get("prediction") or {}).get("raw_label"))      # V7: 'read more' page (lookup only)
    return ok(result)
