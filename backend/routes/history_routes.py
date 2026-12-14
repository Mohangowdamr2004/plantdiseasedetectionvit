"""GET /api/history, DELETE /api/history  (partitioned by the X-Client-Id header)"""

from flask import Blueprint, current_app, request

from backend.utils.responses import error, ok

bp = Blueprint("history", __name__)


def _client_id():
    svc = current_app.extensions["plantify"]["history"]
    cid = request.headers.get("X-Client-Id", "")
    return cid if svc.valid_client_id(cid) else None


@bp.get("/api/history")
def list_history():
    cid = _client_id()
    if not cid:
        return error("missing_client_id", "Send an 'X-Client-Id' header (8-64 chars: letters, digits, '-' or '_').", 400)
    try:
        limit = max(1, min(int(request.args.get("limit", 50)), 200))
        offset = max(0, int(request.args.get("offset", 0)))
    except ValueError:
        return error("invalid_pagination", "'limit' and 'offset' must be integers.", 400)
    items, total = current_app.extensions["plantify"]["history"].list(cid, limit, offset)
    return ok({"items": items, "total": total, "limit": limit, "offset": offset})


@bp.delete("/api/history")
def clear_history():
    cid = _client_id()
    if not cid:
        return error("missing_client_id", "Send an 'X-Client-Id' header (8-64 chars: letters, digits, '-' or '_').", 400)
    deleted = current_app.extensions["plantify"]["history"].clear(cid)
    return ok({"deleted": deleted})
