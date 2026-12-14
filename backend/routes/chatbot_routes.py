"""POST /api/chatbot/ask, GET /api/chatbot/suggestions"""

from flask import Blueprint, current_app, g, request

from backend.utils.responses import error, ok

bp = Blueprint("chatbot", __name__)
MAX_QUESTION_CHARS = 500


@bp.post("/api/chatbot/ask")
def ask():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return error("invalid_json", "Send a JSON body like {\"question\": \"...\"}.", 400)
    question = body.get("question")
    if not isinstance(question, str) or not question.strip():
        return error("missing_question", "The 'question' field is required and must be non-empty text.", 400)
    if len(question) > MAX_QUESTION_CHARS:
        return error("question_too_long", f"Questions are limited to {MAX_QUESTION_CHARS} characters.", 400)
    context = body.get("context_label")
    if context is not None and not isinstance(context, str):
        return error("invalid_context", "'context_label' must be a class name string.", 400)
    from backend.services.assistant_service import assistant_for, tools_for
    svc = current_app.extensions["plantify"]
    uid = g.user["id"] if g.get("user") is not None else None      # personal questions are answered only for a signed-in session, from that user's own records
    result = assistant_for(svc).answer(question.strip(), context_label=context, tools=tools_for(svc, current_app.extensions.get("plantify_auth")) if uid else None, uid=uid)
    return ok(result)


@bp.get("/api/chatbot/suggestions")
def suggestions():
    from backend.services.assistant_service import assistant_for
    return ok(assistant_for(current_app.extensions["plantify"]).suggestions())


@bp.get("/api/chatbot/status")
def status():
    """Whether the OPTIONAL AI layer is on, and which provider/model name is configured. It never carries the API key, the base URL or any prompt: the key exists only in the server's environment."""
    la = current_app.extensions["plantify"].get("llm_assistant")
    ai = la.public() if la is not None else {"enabled": False, "provider": None, "model": None, "shares_user_data": False, "requires_sign_in": True, "daily_limit_per_user": None, "misconfigured": False}
    return ok({"ai": ai, "signed_in": g.get("user") is not None})


@bp.get("/api/chatbot/info")
def info():
    """Which text-pipeline components are active, and what data the RNN was trained on (never KCC)."""
    svc = current_app.extensions["plantify"]
    im = svc["intent_model"]
    return ok({
        "retrieval": "TF-IDF over the knowledge base (verbatim answers, cited sources)",
        "rnn_intent_model": ({"loaded": True, "architecture": "bidirectional GRU question-intent classifier",
                              "training_data": im.meta.get("data"), "best_epoch": im.meta.get("epoch")}
                             if im else {"loaded": False, "reason": "no checkpoint at the configured path"}),
        "kcc_dataset": "not used: no verified KCC data exists in this project",
    })
