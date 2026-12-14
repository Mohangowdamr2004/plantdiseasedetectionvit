"""
POST /api/disease/analyze             image-aware, evidence-grounded analysis (three trained models + visual / text retrieval + verification)
GET  /api/rag/reference/<ref_id>      thumbnail of a retrieved reference photograph (only ids present in the local index)
GET  /api/model/external-evaluation   measured accuracy on independent real-world photographs (kept separate from the held-out PlantVillage test accuracy)
POST /api/feedback                    "this prediction is wrong": stored as PENDING, never ground truth, never changes a model
GET  /api/feedback                    this browser's own submissions and their review status
"""

import json

from flask import Blueprint, current_app, g, request, send_file

from backend.services.analysis_service import AnalysisUnavailable
from backend.services.feedback_service import FeedbackError
from backend.utils.image_utils import ImageValidationError, load_validated_image
from backend.utils.responses import error, ok
from ml.ood.decision import VALIDATION_ERROR

bp = Blueprint("analysis", __name__)


def _truthy(v, default=False):
    return default if v is None else str(v).strip().lower() in {"1", "true", "yes", "on"}


def _account():
    """The V7 account services (None when the account system is not initialised, e.g. in a minimal test app)."""
    return current_app.extensions.get("plantify_auth")


def feedback_client_id():
    """Feedback is partitioned per signed-in user ('user-<id>', never client-supplied) and otherwise by the anonymous browser id, as before."""
    if g.get("user") is not None:
        return f"user-{g.user['id']}"
    cid = request.headers.get("X-Client-Id", "")
    return "" if cid.startswith("user-") else cid                   # the 'user-' namespace belongs to accounts: an anonymous caller cannot claim it


@bp.post("/api/disease/analyze")
def analyze():
    svc = current_app.extensions["plantify"]
    acct = _account()
    uid = g.user["id"] if g.get("user") is not None else None
    if current_app.config.get("REQUIRE_AUTH_FOR_ANALYSIS") and uid is None:
        return error("not_authenticated", "Sign in to analyse a photograph.", 401)

    def failed(reason):
        if uid and acct:
            acct.activity.record(uid, "prediction_failed", {"reason": reason})

    try:
        image = load_validated_image(request.files.get("image"), current_app.config)
    except ImageValidationError as exc:
        failed(exc.code)
        guidance = svc["guidance"].for_state(VALIDATION_ERROR, None) if svc.get("guidance") else None
        return error(exc.code, exc.message, 400, {"state": VALIDATION_ERROR, "guidance": guidance})
    try:
        result = svc["analysis"].analyze(image, explain=_truthy(request.form.get("explain")), filename=getattr(request.files.get("image"), "filename", None))
    except AnalysisUnavailable as exc:
        failed("analysis_unavailable")
        return error("analysis_unavailable", str(exc), 503)
    except FileNotFoundError as exc:
        failed("model_unavailable")
        return error("model_unavailable", f"A required model checkpoint is missing: {exc}", 503)
    except Exception:
        failed("internal_error")
        raise
    cid = request.headers.get("X-Client-Id", "")
    saved = False
    result["saved_prediction_id"] = None
    if uid and acct and _truthy(request.form.get("save_history"), True):
        # signed-in user: the result goes to THEIR history (owned rows), with the photograph only if they opted in to retention AND this request asks for it
        try:
            keep = _truthy(request.form.get("retain_image")) and acct.users.retains_images(uid)
            fname = getattr(request.files.get("image"), "filename", None)
            from werkzeug.utils import secure_filename
            result["saved_prediction_id"] = acct.data.save_prediction(uid, result, result.get("latency_ms"), secure_filename(fname) if fname else None, image if keep else None)
            result["image_retained"] = bool(keep)
            saved = True
            cand = result.get("candidate") or {}
            acct.activity.record(uid, "prediction_completed", {"tier": (result.get("tier") or {}).get("key"), "crop": cand.get("crop")})
        except Exception:  # noqa: BLE001 - a storage problem must never hide the diagnosis the user asked for
            current_app.logger.exception("could not save the prediction to the user's history")
    elif not uid and result["status"] == "CONFIRMED" and _truthy(request.form.get("save_history"), True) and svc["history"].valid_client_id(cid):
        c = result["candidate"]
        top3 = next(m for m in result["models"] if m["key"] == result["primary_model"])["top3"]
        svc["history"].add(cid, {"model": {"key": f"analysis:{result['primary_model']}"}, "low_confidence": False, "top_k": top3,
                                 "prediction": {"raw_label": c["raw_label"], "plant": c["crop"], "disease": c["disease"], "is_healthy": c["is_healthy"], "confidence": c["prediction_confidence"]}},
                           getattr(request.files.get("image"), "filename", None) and __import__("werkzeug.utils", fromlist=["secure_filename"]).secure_filename(request.files["image"].filename))
        saved = True
    result["history_saved"] = saved
    cand_ = result.get("candidate") or {}
    result["disease_info"] = svc["disease_links"].for_label(cand_.get("raw_label")) if cand_.get("raw_label") else None      # V7: the 'read more' page for the detected class (lookup only)
    result["quality_advice"] = svc["quality"].analyse(image)      # V6: actionable photo feedback (never changes the result)
    return ok(result)


@bp.get("/api/rag/reference/<int:ref_id>")
def reference_thumbnail(ref_id):
    p = current_app.extensions["plantify"]["analysis"].reference_thumbnail(ref_id)
    if p is None:
        return error("not_found", "No such reference photograph.", 404)
    return send_file(p, mimetype="image/jpeg", max_age=3600)


@bp.get("/api/model/current-evaluation")
def current_evaluation():
    """V7 master pass (additive, read-only): the measured DEVELOPMENT figures of the rule that is actually served, read from the same config that makes the decisions
    (backend/analysis_config_v3.json). Every figure carries the name of the set it was measured on; none of them is an independent test."""
    cfg = current_app.extensions["plantify"]["analysis"].cfg or {}
    fusion, tiers = cfg.get("fusion") or {}, cfg.get("tiers") or {}
    if not fusion.get("measured_development"):
        return ok({"available": False, "message": "No measured development figures are recorded for the served configuration."})
    return ok({"available": True, "primary_model": cfg.get("primary_model"),
               "fusion": {"weights": fusion.get("weights"), "crop_views": fusion.get("crop_views"), "confirmation_threshold": fusion.get("tau"), "measured_development": fusion["measured_development"]},
               "tiers": {"probable_min_confidence": tiers.get("probable_min_confidence"), "measured_development": tiers.get("measured_development")},
               "model_accuracy": cfg.get("model_accuracy"),
               "note": "Development-set figures (not independent): the set influenced development, so none of these numbers is an estimate of accuracy on new photographs."})


@bp.get("/api/model/external-evaluation")
def external_evaluation():
    svc = current_app.extensions["plantify"]["analysis"]
    summary = svc.external_summary()
    if not summary.get("available"):
        return ok({"available": False, "message": "No external field-image evaluation report exists (run python -m ml.field.evaluate_field)."})
    detail = _truthy(request.args.get("detail"))
    path = svc.root / "ml" / "reports" / "field" / "external_eval.json"
    full = json.load(open(path, encoding="utf-8"))
    if not detail:
        for d in list(full["datasets"].values()) + [full.get("pv_test", {}), full.get("unrelated_test_half", {}), full["pooled_field_test"]]:
            d.pop("confusion_matrix", None)
            d.pop("per_class", None)
    full["available"] = True
    return ok(full)


@bp.post("/api/feedback")
def submit_feedback():
    svc = current_app.extensions["plantify"]
    cid = feedback_client_id()
    if not svc["history"].valid_client_id(cid):
        return error("missing_client_id", "Send an 'X-Client-Id' header (8-64 chars: letters, digits, '-' or '_').", 400)
    form = request.form if request.form else (request.get_json(silent=True) or {})
    snap = svc["analysis"].snapshot(str(form.get("analysis_id", "")))
    snap = dict(snap, analysis_id=str(form.get("analysis_id", ""))) if snap else None
    image = None
    consent = _truthy(form.get("consent_store_image"))
    if consent and request.files.get("image"):
        try:
            image = load_validated_image(request.files.get("image"), current_app.config)
        except ImageValidationError as exc:
            return error(exc.code, exc.message, 400)
    try:
        fid = svc["feedback"].submit(cid, snap, str(form.get("claimed_label", "")), str(form.get("note", "")), consent, image)
    except FeedbackError as exc:
        return error(exc.code, exc.message, 400)
    return ok({"id": fid, "status": "pending",
               "message": "Thank you. Your report is stored as PENDING: it is not ground truth and does not change any model. A reviewer must verify it before it can be used for any future retraining.",
               "image_stored": bool(image is not None)}, 201)


@bp.get("/api/feedback")
def my_feedback():
    svc = current_app.extensions["plantify"]
    cid = feedback_client_id()
    if not svc["history"].valid_client_id(cid):
        return error("missing_client_id", "Send an 'X-Client-Id' header (8-64 chars: letters, digits, '-' or '_').", 400)
    return ok({"items": svc["feedback"].list_for_client(cid)})
