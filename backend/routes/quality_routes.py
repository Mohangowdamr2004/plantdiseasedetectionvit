"""POST /api/image/quality -- fast pre-prediction photo check (no model is loaded): what is wrong with the photograph and how to improve it."""
from flask import Blueprint, current_app, request

from backend.utils.image_utils import ImageValidationError, load_validated_image
from backend.utils.responses import error, ok

bp = Blueprint("quality", __name__)


@bp.post("/api/image/quality")
def image_quality():
    svc = current_app.extensions["plantify"]
    try:
        image = load_validated_image(request.files.get("image"), current_app.config)
    except ImageValidationError as exc:
        return error(exc.code, exc.message, 400)
    return ok(svc["quality"].analyse(image))
