"""
Personal data API (/api/me/*). Authentication is required on every route; every query is scoped to the session's user (see backend/services/user_data.py).

GET    /api/me/dashboard
GET    /api/me/predictions?q=&crop=&tier=&sort=&order=&page=&per_page=
GET    /api/me/predictions/<id>            DELETE /api/me/predictions/<id>        DELETE /api/me/predictions   (clear all)
GET    /api/me/predictions/<id>/image      (only when the photograph was retained with the user's consent)
GET    /api/me/predictions/<id>/report     the individual graphical report of one saved detection (V7 insights)
GET    /api/me/analytics?from=&to=&tz=     aggregates over the user's own saved detections for a date range (V7 insights)
GET/POST /api/me/conversations             GET/PATCH/DELETE /api/me/conversations/<id>        POST /api/me/conversations/<id>/messages
GET    /api/me/activity
"""

import time

from flask import Blueprint, current_app, send_file, request

from backend.auth import A, current_user_id, login_required
from backend.services.analytics import Analytics, RangeError
from backend.services.user_data import NotFound, TIERS
from backend.utils.responses import error, ok

bp = Blueprint("me", __name__)
MAX_QUESTION_CHARS = 500


def _int(name, default, lo, hi):
    try:
        return max(lo, min(int(request.args.get(name, default)), hi))
    except (TypeError, ValueError):
        return default


def _not_found(what):
    return error("not_found", f"No such {what}.", 404)


@bp.get("/api/me/dashboard")
@login_required
def dashboard():
    uid = current_user_id()
    data = A().data.dashboard(uid)
    data["profile_completion"] = A().users.serialize(uid)["profile_completion"]
    acts, _ = A().activity.list(uid, limit=8)
    data["activity"] = acts
    return ok(data)


# ------------------------------------------------------------------------------------------------ predictions
def _throttled_history_access(uid):
    last = A().db.one("SELECT created_at FROM user_activity WHERE user_id=? AND event_type='history_access' ORDER BY created_at DESC LIMIT 1", (uid,))
    if last is None or time.time() - last["created_at"] > 600:
        A().activity.record(uid, "history_access")


@bp.get("/api/me/predictions")
@login_required
def list_predictions():
    uid = current_user_id()
    tier = request.args.get("tier") or None
    if tier and tier not in TIERS:
        return error("invalid_filter", "Unknown tier.", 400)
    sort = request.args.get("sort", "date")
    out = A().data.list_predictions(uid, q=(request.args.get("q") or "").strip()[:80] or None, crop=(request.args.get("crop") or None), tier=tier, sort=sort,
                                    order=request.args.get("order", "desc"), page=_int("page", 1, 1, 100000), per_page=_int("per_page", 10, 1, 100))
    _throttled_history_access(uid)
    return ok(out)


@bp.get("/api/me/predictions/<pid>")
@login_required
def get_prediction(pid):
    try:
        return ok(A().data.get_prediction(current_user_id(), pid))
    except NotFound:
        return _not_found("saved result")


@bp.get("/api/me/predictions/<pid>/report")
@login_required
def prediction_report(pid):
    from backend.services.insights_service import Insights      # lazy: it pulls in the analysis pipeline, which the account-only test app does not need
    svc = current_app.extensions["plantify"]
    try:
        return ok(Insights(A().data, svc["disease_links"], svc["recommender"], svc["guidance"], svc["kb"]).report(current_user_id(), pid))
    except NotFound:
        return _not_found("saved result")


@bp.get("/api/me/analytics")
@login_required
def analytics():
    try:
        tz = int(request.args.get("tz", 0))
    except (TypeError, ValueError):
        return error("invalid_tz", "'tz' must be a whole number of minutes.", 400)
    try:
        return ok(Analytics(A().db).summary(current_user_id(), request.args.get("from") or None, request.args.get("to") or None, tz))
    except RangeError as exc:
        return error("invalid_range", str(exc), 400)


@bp.get("/api/me/predictions/<pid>/image")
@login_required
def prediction_image(pid):
    try:
        p = A().data.prediction_image_path(current_user_id(), pid)
    except NotFound:
        return _not_found("stored photograph")
    resp = send_file(p, mimetype="image/jpeg", max_age=0)
    resp.headers["Cache-Control"] = "private, no-store"
    return resp


@bp.delete("/api/me/predictions/<pid>")
@login_required
def delete_prediction(pid):
    try:
        A().data.delete_prediction(current_user_id(), pid)
    except NotFound:
        return _not_found("saved result")
    A().activity.record(current_user_id(), "history_delete", {"scope": "one"})
    return ok({"deleted": 1})


@bp.delete("/api/me/predictions")
@login_required
def clear_predictions():
    n = A().data.clear_predictions(current_user_id())
    A().activity.record(current_user_id(), "history_delete", {"scope": "all", "count": n})
    return ok({"deleted": n})


# ------------------------------------------------------------------------------------------------ conversations
@bp.get("/api/me/conversations")
@login_required
def list_conversations():
    items, total = A().data.list_conversations(current_user_id(), q=(request.args.get("q") or "").strip()[:80] or None, limit=_int("limit", 50, 1, 100), offset=_int("offset", 0, 0, 100000))
    return ok({"items": items, "total": total})


@bp.post("/api/me/conversations")
@login_required
def create_conversation():
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return error("invalid_json", "Send a JSON body.", 400)
    context = body.get("context_label")
    if context is not None and (not isinstance(context, str) or len(context) > 120):
        return error("invalid_context", "'context_label' must be a class name string.", 400)
    title = body.get("title")
    if title is not None and (not isinstance(title, str) or len(title.strip()) > 120):
        return error("invalid_title", "Enter a title of 1-120 characters.", 400)
    cid = A().data.create_conversation(current_user_id(), title, context)
    A().activity.record(current_user_id(), "assistant_conversation")
    return ok(A().data.get_conversation(current_user_id(), cid), 201)


@bp.get("/api/me/conversations/<cid>")
@login_required
def get_conversation(cid):
    try:
        return ok(A().data.get_conversation(current_user_id(), cid))
    except NotFound:
        return _not_found("conversation")


@bp.patch("/api/me/conversations/<cid>")
@login_required
def rename_conversation(cid):
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error("invalid_json", "Send a JSON body.", 400)
    try:
        A().data.rename_conversation(current_user_id(), cid, body.get("title"))
    except NotFound:
        return _not_found("conversation")
    except ValueError as exc:
        return error("invalid_title", str(exc), 400)
    return ok(A().data.get_conversation(current_user_id(), cid))


@bp.delete("/api/me/conversations/<cid>")
@login_required
def delete_conversation(cid):
    try:
        A().data.delete_conversation(current_user_id(), cid)
    except NotFound:
        return _not_found("conversation")
    A().activity.record(current_user_id(), "conversation_delete")
    return ok({"deleted": 1})


def _retained_photo(uid, pid):
    """The photograph the user chose to retain with one of THEIR detections, re-encoded for the AI request (no metadata, bounded size), or None."""
    from PIL import Image
    from backend.services.vision_service import prepare_image
    try:
        path = A().data.prediction_image_path(uid, pid)
        s = current_app.extensions["plantify"]["vision"].settings
        with Image.open(path) as im:
            return prepare_image(im.convert("RGB"), s.max_edge, s.jpeg_quality)[0]
    except Exception:  # noqa: BLE001 - not retained / file gone
        return None


@bp.post("/api/me/conversations/<cid>/messages")
@login_required
def ask_in_conversation(cid):
    """Runs the assistant router (personal records / disease knowledge base / care guides; no LLM unless the operator configured an external one) and stores the exchange under this conversation."""
    uid = current_user_id()
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error("invalid_json", "Send a JSON body like {\"question\": \"...\"}.", 400)
    question = body.get("question")
    if not isinstance(question, str) or not question.strip():
        return error("missing_question", "The 'question' field is required and must be non-empty text.", 400)
    if len(question) > MAX_QUESTION_CHARS:
        return error("question_too_long", f"Questions are limited to {MAX_QUESTION_CHARS} characters.", 400)
    try:
        conv = A().data.get_conversation(uid, cid)
    except NotFound:
        return _not_found("conversation")
    context = body.get("context_label") if isinstance(body.get("context_label"), str) else conv.get("context_label")
    from backend.services.assistant_service import assistant_for, tools_for
    svc = current_app.extensions["plantify"]
    image_ids, report_pid, retained = body.get("image_ids") or [], body.get("report_prediction_id"), body.get("retained_prediction_ids") or []
    if not (isinstance(image_ids, list) and all(isinstance(i, str) and len(i) <= 64 for i in image_ids) and len(image_ids) <= 4
            and isinstance(retained, list) and all(isinstance(i, str) and len(i) <= 64 for i in retained) and len(retained) <= 4
            and (report_pid is None or (isinstance(report_pid, str) and len(report_pid) <= 64))):
        return error("invalid_images", "'image_ids' and 'retained_prediction_ids' must be short lists of ids, 'report_prediction_id' an id.", 400)
    if (image_ids or report_pid or retained) and svc.get("vision_chat") is not None:
        # a turn with photographs (or a saved AI assessment): the vision chat path. The ids are looked up under THIS session's user only.
        reply = svc["vision_chat"].answer(svc, assistant_for(svc), question.strip(), uid, tools_for(svc, A()), conv["messages"], context, image_ids, report_pid, retained,
                                          load_report=lambda u, p: svc["vision"].get_report(u, prediction_id=p), load_retained=_retained_photo)
        reply["image_count"] = len(image_ids) + len(retained)
    else:
        # the router sends personal questions to the user's OWN records (uid = this session's user), disease questions to the knowledge base, care questions to the care guides
        reply = assistant_for(svc).answer(question.strip(), context_label=context, tools=tools_for(svc, A()), uid=uid, history=conv["messages"])
        if image_ids or report_pid or retained:                       # photographs were attached but the photo analysis is switched off on this server
            msg = "Photo analysis is not enabled on this server, so the attached photograph was not used. The answer above is to your text only."
            reply["notes"] = list(reply.get("notes") or []) + [msg]
            reply["ai_status"] = {"state": "unavailable", "kind": "vision_disabled", "reason": "AI photo analysis is not enabled on this server", "message": msg}
    title = A().data.add_exchange(uid, cid, question.strip(), reply)
    A().activity.record(uid, "assistant_message", {"grounded": bool(reply.get("grounded")), "ai": (reply.get("ai_status") or {}).get("state") == "used"})
    return ok({"reply": reply, "conversation": {"id": cid, "title": title}})


# ------------------------------------------------------------------------------------------------ activity
@bp.get("/api/me/activity")
@login_required
def activity():
    items, total = A().activity.list(current_user_id(), limit=_int("limit", 30, 1, 100), offset=_int("offset", 0, 0, 100000))
    return ok({"items": items, "total": total})
