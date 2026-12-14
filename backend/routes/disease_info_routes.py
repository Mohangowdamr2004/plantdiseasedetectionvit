"""
GET /api/disease-info?label=<raw class label>   the external information page for one supported class (additive, read-only, public: it exposes no user data)
GET /api/disease-info                           the same for all 36 classes (used by the tests and the coverage page)
"""

from flask import Blueprint, current_app, request

from backend.utils.responses import error, ok

bp = Blueprint("disease_info", __name__)


@bp.get("/api/disease-info")
def disease_info():
    links = current_app.extensions["plantify"]["disease_links"]
    label = request.args.get("label")
    if label is None:
        return ok({"items": [links.for_label(k) for k in links.labels()]})
    info = links.for_label(label)
    if info is None:
        return error("unknown_class", "That is not one of the supported crop / condition classes.", 404)
    return ok(info)
