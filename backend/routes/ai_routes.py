"""
The multimodal AI endpoints (every one is additive; nothing here changes /api/disease/analyze or any ML behaviour).

GET    /api/ai/status                    which AI features are on, the model NAMES, the limits, the user's consent state (never the key, the endpoint or a prompt)
GET    /api/ai/consent                   the consent text and whether this user has accepted it
POST   /api/ai/consent                   {"accept": true}  record consent to send photographs to the external AI provider   (DELETE withdraws it and deletes the images held for chat)
POST   /api/ai/vision/analyze            multipart: image, prediction_id (optional)  ->  the AI visual assessment next to the stored ML result, and their comparison
GET    /api/ai/vision/report/<pid>       the saved AI visual assessment of one of the user's own detections
POST   /api/ai/chat-images               multipart: image  -> {image_id}: a photograph held in memory for follow-up questions in the assistant chat
GET    /api/ai/chat-images/<id>          the photograph back (preview), only for the user who uploaded it      DELETE removes it
GET    /api/ai/usage                     admin: measured calls / tokens / estimated cost since the server started
"""

from flask import Blueprint, Response, current_app, g, request

from backend.auth import A, admin_required, current_user_id, login_required
from backend.services.llm_service import LLMError
from backend.services.user_data import NotFound
from backend.services.vision_service import CONSENT_TEXT, CONSENT_VERSION, SUPPORTED_LABELS, ml_summary, pretty, prepare_image
from backend.utils.image_utils import ImageValidationError, load_validated_image
from backend.utils.responses import error, ok

bp = Blueprint("ai", __name__)

KNOWLEDGE_SECTIONS = ("Symptoms", "Distinguishing Features", "Warning Signs", "Prevention", "When To Consult An Expert")
RATE_KINDS = {"rate_limit", "limit_user", "limit_total", "limit_minute"}


def vision():
    return current_app.extensions["plantify"].get("vision")


def llm_error(e):
    status = 429 if e.kind in RATE_KINDS else 502
    return error(f"ai_{e.kind}", f"The AI service could not be used: {e.reason}. Your ML result is unaffected.", status, {"kind": e.kind})


def require_vision():
    v = vision()
    if v is None or not v.enabled:
        return None, error("vision_disabled", "AI photo analysis is not enabled on this server. The ML result is unaffected.", 503)
    return v, None


def knowledge_for(svc, label):
    """Verified, retrieved Plantify knowledge-base text for one supported class (verbatim, with its document id), plus the 'read more' pages. Never model-written."""
    kb = svc.get("kb")
    if not label or kb is None:
        return None
    doc = kb.doc_for_label(label)
    sections = [{"title": s, "text": kb.section(doc, s)[:1500]} for s in KNOWLEDGE_SECTIONS if doc and kb.section(doc, s)]
    links = svc["disease_links"].for_label(label) if svc.get("disease_links") else None
    return {"label": label, "name": pretty(label), "document": doc, "sections": sections, "disease_info": links,
            "provenance": "Plantify knowledge base (project-authored text, retrieved verbatim; not reviewed by an agronomist)"}


def build_report(svc, out):
    """Everything the result page shows, in three separately labelled parts. The ML part is the stored result, untouched."""
    ml, ai, cmp_ = out.get("ml"), out["assessment"], out["comparison"]
    return {"ml_result": ml, "ai_assessment": ai, "comparison": cmp_, "model": out["model"], "usage": out.get("usage"), "with_ml_context": out.get("with_ml_context"),
            "knowledge": {"ml_class": knowledge_for(svc, cmp_.get("ml_class")), "ai_class": knowledge_for(svc, cmp_.get("ai_class")) if cmp_.get("ai_class") != cmp_.get("ml_class") else None},
            "provenance": {"ml_result": "Plantify ML models (ViT-B/16 + MobileNetV2, fused). Unchanged by the AI.",
                           "ai_assessment": "AI visual interpretation of this photograph by an external model. An opinion: not verified, not a diagnosis, and no confidence figure is given.",
                           "knowledge": "Retrieved, verbatim text of the Plantify knowledge base."}}


# ------------------------------------------------------------------------------------------------ status + consent
@bp.get("/api/ai/status")
def status():
    svc = current_app.extensions["plantify"]
    la = svc.get("llm_assistant")
    text = la.public() if la is not None else {"enabled": False, "provider": None, "model": None, "shares_user_data": False, "requires_sign_in": True, "daily_limit_per_user": None, "misconfigured": False}
    uid = g.user["id"] if g.get("user") is not None else None
    v = vision()
    image = v.public(uid) if v is not None else {"enabled": False, "model": None, "requires_sign_in": True, "misconfigured": False}
    return ok({"text": text, "image": image, "history_sharing": {"enabled": bool(text.get("shares_user_data"))}, "signed_in": uid is not None,
               "note": "Each of the three features is a separate switch on the server and is off until the server owner turns it on."})


@bp.get("/api/ai/consent")
@login_required
def get_consent():
    v = vision()
    if v is None or not v.enabled:
        return ok({"enabled": False, "notice": None, "consent": {"granted": False, "version": CONSENT_VERSION}})
    return ok({"enabled": True, "notice": CONSENT_TEXT, "consent": v.consent.status(current_user_id())})


@bp.post("/api/ai/consent")
@login_required
def give_consent():
    v, err = require_vision()
    if err:
        return err
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or body.get("accept") is not True or body.get("version") != CONSENT_VERSION:
        return error("consent_not_given", "Consent must be given explicitly, for the current notice version.", 400)
    v.consent.grant(current_user_id())
    A().activity.record(current_user_id(), "ai_image_consent", {"granted": True})
    return ok({"consent": v.consent.status(current_user_id())})


@bp.delete("/api/ai/consent")
@login_required
def withdraw_consent():
    v = vision()
    uid = current_user_id()
    n = 0
    if v is not None and v.consent is not None:
        v.consent.revoke(uid)
        n = v.images.purge_user(uid)
    A().activity.record(uid, "ai_image_consent", {"granted": False})
    return ok({"consent": {"granted": False, "version": CONSENT_VERSION}, "images_deleted": n})


# ------------------------------------------------------------------------------------------------ the AI visual assessment of one photograph
@bp.post("/api/ai/vision/analyze")
@login_required
def analyze():
    svc = current_app.extensions["plantify"]
    uid = current_user_id()
    v, err = require_vision()
    if err:
        return err
    if not v.consent.has(uid):
        return error("consent_required", "Consent is needed before a photograph is sent to the external AI provider.", 403, {"notice": CONSENT_TEXT})
    try:
        image = load_validated_image(request.files.get("image"), current_app.config)
    except ImageValidationError as exc:
        return error(exc.code, exc.message, 400)
    pid = (request.form.get("prediction_id") or "").strip() or None
    ml = None
    if pid:
        try:
            ml = ml_summary(A().data.get_prediction(uid, pid)["result"])           # the user's OWN saved ML result; another user's id is a 404
        except NotFound:
            return error("not_found", "No such detection.", 404)
    jpeg, _, _ = prepare_image(image, v.settings.max_edge, v.settings.jpeg_quality)
    try:
        out = v.analyse(uid, jpeg, ml=ml if (request.form.get("use_ml_context", "true").lower() not in ("0", "false", "no")) else None)
    except LLMError as e:
        return llm_error(e)
    if ml is not None and not out.get("ml"):                                          # the user asked for a blind assessment: the ML result is still shown next to it
        from backend.services.vision_service import compare
        out["ml"], out["comparison"] = ml, compare(ml, out["assessment"])
    report = build_report(svc, out)
    if pid:
        try:
            report["report_id"] = v.save_report(uid, pid, out)
        except Exception:  # noqa: BLE001 - a storage problem must not hide the assessment that was already paid for
            current_app.logger.exception("could not save the AI visual assessment")
    A().activity.record(uid, "ai_image_analysis", {"verdict": out["comparison"]["verdict"], "sufficient": bool(out["assessment"]["sufficient_for_assessment"])})
    return ok(report)


@bp.get("/api/ai/vision/report/<pid>")
@login_required
def saved_report(pid):
    v = vision()
    if v is None or v.db is None:
        return error("vision_disabled", "AI photo analysis is not enabled on this server.", 503)
    r = v.get_report(current_user_id(), prediction_id=pid)
    if r is None:
        return error("not_found", "No AI visual assessment is saved for this detection.", 404)
    svc = current_app.extensions["plantify"]
    out = {"ml": r["ml"], "assessment": r["assessment"], "comparison": r["comparison"], "model": r["model"], "with_ml_context": r["with_ml_context"], "usage": None}
    rep = build_report(svc, out)
    rep.update(report_id=r["id"], created_at=r["created_at"])
    return ok(rep)


# ------------------------------------------------------------------------------------------------ photographs held for the assistant chat
@bp.post("/api/ai/chat-images")
@login_required
def upload_chat_image():
    uid = current_user_id()
    v, err = require_vision()
    if err:
        return err
    if not v.consent.has(uid):
        return error("consent_required", "Consent is needed before a photograph is sent to the external AI provider.", 403, {"notice": CONSENT_TEXT})
    try:
        image = load_validated_image(request.files.get("image"), current_app.config)
    except ImageValidationError as exc:
        return error(exc.code, exc.message, 400)
    jpeg, w, h = prepare_image(image, v.settings.max_edge, v.settings.jpeg_quality)
    iid = v.images.put(uid, jpeg, w, h)
    return ok({"image_id": iid, "width": w, "height": h, "expires_in_seconds": v.settings.retention_minutes * 60,
               "message": "The photograph is held in server memory only for follow-up questions in this chat. It is sent to the AI provider each time you ask about it."}, 201)


@bp.get("/api/ai/chat-images/<iid>")
@login_required
def get_chat_image(iid):
    v = vision()
    item = v.images.get(current_user_id(), iid) if v is not None else None
    if item is None:
        return error("not_found", "This photograph is no longer held (it expired or was deleted). Upload it again.", 404)
    resp = Response(item["data"], mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "private, no-store"
    return resp


@bp.delete("/api/ai/chat-images/<iid>")
@login_required
def delete_chat_image(iid):
    v = vision()
    return ok({"deleted": bool(v is not None and v.images.delete(current_user_id(), iid))})


# ------------------------------------------------------------------------------------------------ measured usage (operator)
@bp.get("/api/ai/usage")
@admin_required
def usage():
    svc = current_app.extensions["plantify"]
    out = {}
    v = vision()
    if v is not None and v.engine is not None:
        t = v.engine.totals
        out["image"] = {**t, "estimated_cost_usd": round(v.settings.cost_usd(t["input_tokens"], t["output_tokens"]), 6), "prices_usd_per_million_tokens": {"input": v.settings.price_in_per_m, "output": v.settings.price_out_per_m},
                        "note": "Counted since this server process started; prices are the configured list prices, not an invoice."}
    la = svc.get("llm_assistant")
    if la is not None:
        out["text"] = dict(la.engine.totals)
    return ok(out)
