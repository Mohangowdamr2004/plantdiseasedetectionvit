"""
Account API (all routes require a signed-in session; the user is ALWAYS the session's user).

GET/PATCH /api/account/profile          view / edit the profile (name, language, country, state, district, farming role, preferred crops)
PATCH     /api/account/identity         change the username and / or e-mail address -- needs the CURRENT password
POST      /api/account/password         change the password -- needs the current password; signs every other session out
GET/PATCH /api/account/preferences      theme, language, notifications, image retention
PUT/DELETE/GET /api/account/photo       profile photo (multipart 'photo'); re-encoded to a 256 px JPEG, served only to its owner
POST      /api/account/delete           permanent deletion -- needs the current password and the word DELETE
GET       /api/account/export           everything stored about the account, as JSON (never the password hash)
GET       /api/account/options          the choices the profile form offers (languages, roles, supported crops)

Every action that changes a credential or destroys data re-checks the current password, and wrong guesses are throttled per account (5 per 15 minutes).
"""

import json
import time

from flask import Blueprint, current_app, g, make_response, request, send_file

from backend.auth import A, client_ip_key, current_user_id, login_required
from backend.auth.identity import InvalidIdentity, normalize_email, normalize_username, validate_password
from backend.auth.security import RateLimited
from backend.auth.users import FARMING_ROLES, LANGUAGES, THEMES, Taken, UserError
from backend.routes.auth_routes import MAX_SECRET_LEN, rate_limited
from backend.utils.responses import error, ok

bp = Blueprint("account", __name__)


def _json():
    body = request.get_json(silent=True)
    return body if isinstance(body, dict) else None


def _user_error(exc):
    return error(exc.code, exc.message, exc.status)


@bp.get("/api/account/options")
@login_required
def options():
    return ok({"languages": [{"code": k, "label": v} for k, v in LANGUAGES.items()], "farming_roles": [{"code": k, "label": v} for k, v in FARMING_ROLES.items()],
               "themes": list(THEMES), "crops": A().users.crops()})


@bp.get("/api/account/profile")
@login_required
def get_profile():
    return ok(A().users.serialize(current_user_id()))


@bp.patch("/api/account/profile")
@login_required
def patch_profile():
    body = _json()
    if body is None:
        return error("invalid_json", "Send a JSON body.", 400)
    try:
        changed = A().users.update_profile(current_user_id(), body)
    except UserError as exc:
        return _user_error(exc)
    A().activity.record(current_user_id(), "profile_update", {"fields": ",".join(changed)})
    return ok(A().users.serialize(current_user_id()))


@bp.get("/api/account/preferences")
@login_required
def get_preferences():
    return ok(A().users.serialize(current_user_id())["preferences"])


@bp.patch("/api/account/preferences")
@login_required
def patch_preferences():
    body = _json()
    if body is None:
        return error("invalid_json", "Send a JSON body.", 400)
    try:
        changed = A().users.update_preferences(current_user_id(), body)
    except UserError as exc:
        return _user_error(exc)
    A().activity.record(current_user_id(), "settings_update", {"fields": ",".join(changed)})
    return ok(A().users.serialize(current_user_id())["preferences"])


@bp.put("/api/account/photo")
@login_required
def put_photo():
    f = request.files.get("photo")
    if f is None:
        return error("missing_photo", "Choose a photo to upload.", 400)
    try:
        A().users.set_photo(current_user_id(), f.stream)
    except UserError as exc:
        return _user_error(exc)
    A().activity.record(current_user_id(), "photo_update", {"action": "set"})
    return ok({"has_photo": True})


@bp.delete("/api/account/photo")
@login_required
def delete_photo():
    A().users.remove_photo(current_user_id())
    A().activity.record(current_user_id(), "photo_update", {"action": "removed"})
    return ok({"has_photo": False})


@bp.get("/api/account/photo")
@login_required
def get_photo():
    p = A().users.photo_path(current_user_id())
    if p is None:
        return error("not_found", "No profile photo.", 404)
    resp = send_file(p, mimetype="image/jpeg", max_age=0)
    resp.headers["Cache-Control"] = "private, no-cache"
    return resp


# ---------------------------------------------------------------------------------------------- re-authentication
def _reauthenticate(body):
    """None when `current_password` is right; otherwise the error response. Wrong guesses are counted per account so a stolen session cannot be used to guess the password."""
    uid = current_user_id()
    key = A().keys.mac("reauth", uid)
    blocked, retry = A().limiter.blocked("reauth_fail_user", key, 5, 900)
    if blocked:
        return rate_limited(RateLimited(retry, "reauth_fail_user"))
    password = body.get("current_password")
    user = A().users.get(uid)
    if not (isinstance(password, str) and 0 < len(password) <= MAX_SECRET_LEN and A().passwords.verify(user["password_hash"], password)):
        A().limiter.record("reauth_fail_user", key)
        A().audit.log("reauth_failed", "denied", actor=uid, ip_key=client_ip_key(), details={"path": request.path[:60]})
        return error("wrong_password", "Your current password is not correct.", 403, {"field": "current_password"})
    return None


@bp.patch("/api/account/identity")
@login_required
def patch_identity():
    body = _json()
    if body is None:
        return error("invalid_json", "Send a JSON body.", 400)
    if "username" not in body and "email" not in body:
        return error("nothing_to_change", "Give a new username and / or email address.", 400)
    try:
        username = normalize_username(body["username"]) if "username" in body else None
        email = normalize_email(body["email"]) if "email" in body else None
    except InvalidIdentity as exc:
        return error(exc.code, str(exc), 400, {"field": exc.field})
    bad = _reauthenticate(body)
    if bad:
        return bad
    try:
        changed = A().users.update_identity(current_user_id(), username, email)
    except Taken as exc:
        return error(f"{exc.field}_taken", "That username is already taken." if exc.field == "username" else "An account with that email address already exists.", 409, {"field": exc.field})
    if changed:
        A().activity.record(current_user_id(), "identity_update", {"fields": ",".join(changed)})
        A().audit.log("identity_changed", "ok", actor=current_user_id(), ip_key=client_ip_key(), details={"fields": ",".join(changed)})
    return ok(A().users.serialize(current_user_id()))


@bp.post("/api/account/password")
@login_required
def change_password():
    body = _json()
    if body is None:
        return error("invalid_json", "Send a JSON body.", 400)
    new = body.get("new_password")
    user = A().users.get(current_user_id())
    try:
        validate_password(new, user["username"], user["email"])
        if body.get("confirm_password") != new:
            raise InvalidIdentity("The two new passwords do not match.", "password_mismatch", "confirm_password")
        if new == body.get("current_password"):
            raise InvalidIdentity("Choose a password different from the current one.", "weak_password", "new_password")
    except InvalidIdentity as exc:
        return error(exc.code, str(exc), 400, {"field": "new_password" if exc.field == "password" else exc.field})
    bad = _reauthenticate(body)
    if bad:
        return bad
    uid = current_user_id()
    A().users.set_password(uid, A().passwords.hash(new))
    revoked = A().sessions.revoke_all(uid, except_session=g.session["id"])          # every OTHER device is signed out; this one stays, with a fresh cookie value
    fresh = A().sessions.rotate_now(g.session["id"])
    if fresh:
        g.set_cookie = (fresh, g.session["expires_at"], bool(g.session["persistent"]))
    A().activity.record(uid, "password_change", {"other_sessions_signed_out": revoked})
    A().audit.log("password_changed", "ok", actor=uid, ip_key=client_ip_key(), details={"other_sessions_signed_out": revoked})
    return ok({"changed": True, "other_sessions_signed_out": revoked})


# ---------------------------------------------------------------------------------------------- deletion
@bp.post("/api/account/delete")
@login_required
def delete_account():
    body = _json() or {}
    if body.get("confirm") != "DELETE":
        return error("confirmation_required", "Type DELETE to confirm that you want to permanently delete your account.", 400)
    bad = _reauthenticate({"current_password": body.get("password")})
    if bad:
        return bad
    uid = current_user_id()
    ip_key = client_ip_key()
    counts = A().users.delete(uid)
    extra = A().extra_cleanup
    if extra:
        try:
            extra(uid)
        except Exception:  # noqa: BLE001
            current_app.logger.exception("extra account cleanup failed")
    A().audit.log("account_deleted", "ok", actor=uid, ip_key=ip_key, details={k: v for k, v in (counts or {}).items()})
    g.clear_cookie, g.set_cookie = True, None
    return ok({"deleted": True, "removed": counts})


@bp.get("/api/account/export")
@login_required
def export():
    data = A().users.export(current_user_id())
    A().activity.record(current_user_id(), "data_export")
    resp = make_response(json.dumps(data, indent=2, ensure_ascii=False))
    resp.headers["Content-Type"] = "application/json; charset=utf-8"
    resp.headers["Content-Disposition"] = "attachment; filename=plantify-my-data.json"
    return resp
