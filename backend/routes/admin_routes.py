"""
Administration API. Only accounts whose `role` is 'admin' may call it; admin rights are granted ONLY from the command line (python -m backend.auth.cli make-admin ...),
never through any API, and a normal user cannot reach these routes (403, recorded in the audit log).

An administrator sees aggregate figures and a MASKED user list (no private records: predictions, conversations, photographs and full e-mail addresses are never exposed here; password hashes are never selected).

GET  /api/admin/overview
GET  /api/admin/users?limit=&offset=
POST /api/admin/users/<id>/status     {"status": "active" | "suspended"}  (suspending revokes the user's sessions; an admin cannot suspend themself)
GET  /api/admin/audit?limit=&offset=&action=
"""

import time

from flask import Blueprint, request

from backend.auth import A, admin_required, client_ip_key, current_user_id
from backend.utils.responses import error, ok

bp = Blueprint("admin", __name__)


def _mask(address):
    if not address:
        return None
    local, _, domain = address.partition("@")
    return (local[:1] + "***@" + domain) if local else "***@" + domain


def _int(name, default, lo, hi):
    try:
        return max(lo, min(int(request.args.get(name, default)), hi))
    except (TypeError, ValueError):
        return default


@bp.get("/api/admin/overview")
@admin_required
def overview():
    db, now = A().db, time.time()
    with db.read() as c:
        q = lambda sql, *a: c.execute(sql, a).fetchone()[0]  # noqa: E731
        data = {"users_total": q("SELECT COUNT(*) FROM users"), "users_suspended": q("SELECT COUNT(*) FROM users WHERE status='suspended'"),
                "admins": q("SELECT COUNT(*) FROM users WHERE role='admin'"), "signups_7d": q("SELECT COUNT(*) FROM users WHERE created_at>?", now - 7 * 86400),
                "active_sessions": q("SELECT COUNT(*) FROM auth_sessions WHERE revoked_at IS NULL AND expires_at>? AND idle_expires_at>?", now, now),
                "predictions_total": q("SELECT COUNT(*) FROM user_predictions"), "conversations_total": q("SELECT COUNT(*) FROM conversations"),
                "failed_logins_24h": q("SELECT COUNT(*) FROM audit_log WHERE action='login_failed' AND at>?", now - 86400),
                "rate_limited_24h": q("SELECT COUNT(*) FROM audit_log WHERE action IN ('login_rate_limited','register_rate_limited') AND at>?", now - 86400),
                "accounts_without_password": q("SELECT COUNT(*) FROM users WHERE password_hash IS NULL")}
    return ok(data)


@bp.get("/api/admin/users")
@admin_required
def users():
    limit, offset = _int("limit", 50, 1, 200), _int("offset", 0, 0, 1000000)
    with A().db.read() as c:
        rows = c.execute("SELECT id, full_name, username, email, role, status, created_at, last_login_at, password_hash IS NULL AS no_password FROM users ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
        total = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    return ok({"total": total, "items": [{"id": r["id"], "name": r["full_name"][:1] + "***", "username": r["username"], "email": _mask(r["email"]), "no_password": bool(r["no_password"]),
                                           "role": r["role"], "status": r["status"], "created_at": r["created_at"],
                                           "last_login_at": r["last_login_at"]} for r in rows]})


@bp.post("/api/admin/users/<uid>/status")
@admin_required
def set_status(uid):
    body = request.get_json(silent=True) or {}
    status = body.get("status") if isinstance(body, dict) else None
    if status not in ("active", "suspended"):
        return error("invalid_status", "Status must be 'active' or 'suspended'.", 400)
    if uid == current_user_id():
        return error("not_allowed", "You cannot change your own status.", 400)
    with A().db.tx() as c:
        u = c.execute("SELECT id, role FROM users WHERE id=?", (uid,)).fetchone()
        if u is None:
            return error("not_found", "No such user.", 404)
        if u["role"] == "admin":
            return error("not_allowed", "Administrator accounts are managed from the command line.", 403)
        c.execute("UPDATE users SET status=?, updated_at=? WHERE id=?", (status, time.time(), uid))
    if status == "suspended":
        A().sessions.revoke_all(uid)
    A().audit.log("admin_set_status", "ok", actor=current_user_id(), target_type="user", target_id=uid, ip_key=client_ip_key(), details={"status": status})
    return ok({"id": uid, "status": status})


@bp.get("/api/admin/audit")
@admin_required
def audit():
    return ok({"items": A().audit.recent(_int("limit", 100, 1, 500), _int("offset", 0, 0, 1000000), request.args.get("action") or None)})
