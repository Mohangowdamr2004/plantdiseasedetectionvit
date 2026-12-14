"""GET /api/reference/healthy  (which crops have a healthy reference)  and  GET /api/reference/healthy/<crop_key>  (the image)."""

import re

from flask import Blueprint, current_app, send_from_directory

from backend.utils.responses import error, ok

bp = Blueprint("reference", __name__)
CROP_KEY = re.compile(r"[a-z0-9_]{1,40}")


@bp.get("/api/reference/healthy")
def list_healthy_references():
    refs = current_app.extensions["plantify"]["references"]
    return ok({
        "what_this_is": refs.doc.get("what_this_is"),
        "crops": [{"crop_key": k, "crop": r["raw_crop"], "image_url": f"/api/reference/healthy/{k}",
                   "source_dataset_path": r["source_dataset_path"]} for k, r in sorted(refs.refs.items())],
        "crops_without_healthy_class": refs.doc.get("crops_without_healthy_class", []),
    })


@bp.get("/api/reference/healthy/<crop_key>")
def healthy_reference_image(crop_key):
    """Serves backend/reference_images/<crop_key>.jpg only for keys present (and hash-verified) in references.json."""
    refs = current_app.extensions["plantify"]["references"]
    if not CROP_KEY.fullmatch(crop_key):
        return error("invalid_name", "Invalid crop key.", 400)
    path = refs.image_path(crop_key)
    if path is None:
        return error("not_found", "No verified healthy reference image exists for this crop.", 404)
    return send_from_directory(path.parent, path.name, mimetype="image/jpeg")
