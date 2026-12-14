"""
Authentication API: username / e-mail + password (Argon2id). There is no one-time code, no e-mail delivery and no verification step.

POST /api/auth/register   {full_name, username, email, password, confirm_password, remember?}  -> creates the account AND a session (201)
POST /api/auth/login      {identifier, password, remember?}   identifier = username or e-mail address        -> session
GET  /api/auth/me         {authenticated, user, csrf_token}  (always 200)
POST /api/auth/logout     revokes this session
POST /api/auth/logout-all revokes every other session of this account
POST /api/auth/session/refresh  rotates the session cookie now
GET  /api/auth/sessions   this account's active sessions

Brute-force protection: failed sign-ins are counted per client address and per identifier (keyed hashes, never the raw value) and answered with 429 once a limit is
reached. Every failure -- unknown account, wrong password, suspended account, account without a password -- gets the SAME 401 answer and costs the same time.
"""

import time

from flask import Blueprint, g, request

from backend.auth import A, client_ip_key, current_user_id, login_required
from backend.auth.identity import InvalidIdentity, normalize_email, normalize_identifier, normalize_username, validate_password
from backend.auth.security import RateLimited
from backend.auth.users import Taken, UserError
from backend.utils.responses import error, ok

bp = Blueprint("auth", __name__)
INVALID_LOGIN = "Incorrect username/email or password."
MAX_SECRET_LEN = 1024                    # anything longer is refused before hashing (a cheap guard against huge request bodies)


def rate_limited(exc):
    resp, status = error("rate_limited", "Too many attempts. Please wait before trying again.", 429, {"retry_after": exc.retry_after})
    resp.headers["Retry-After"] = str(exc.retry_after)
    return resp, status


def _json():
    body = request.get_json(silent=True)
    return body if isinstance(body, dict) else None


def _cfg(name, default):
    from flask import current_app
    return int(current_app.config.get(name, default))


def _session_response(user_id, csrf_session_id, status=200):
    return ok({"authenticated": True, "user": A().users.serialize(user_id), "csrf_token": A().keys.csrf(csrf_session_id)}, status)


def _field_error(exc):
    return error(exc.code, str(exc), 400, {"field": exc.field} if exc.field else None)


# ------------------------------------------------------------------------------------------------ register
@bp.post("/api/auth/register")
def register():
    body = _json()
    if body is None:
        return error("invalid_json", "Send a JSON body.", 400)
    ip_key = client_ip_key()
    try:
        A().limiter.enforce("register_ip", ip_key, _cfg("REGISTER_PER_HOUR_IP", 10), 3600)
    except RateLimited as exc:
        A().audit.log("register_rate_limited", "denied", ip_key=ip_key)
        return rate_limited(exc)
    try:
        optional = ("language", "country", "state", "district", "farming_role", "preferred_crops")      # the sign-up form only asks for the five credential fields; these are accepted (and validated) too
        fields = A().users.validate_profile_input({"full_name": body.get("full_name"), **{k: body[k] for k in optional if k in body}}, creating=True)
        username = normalize_username(body.get("username"))
        email = normalize_email(body.get("email"))
        password = body.get("password")
        validate_password(password, username, email)
        if body.get("confirm_password") != password:
            raise InvalidIdentity("The two passwords do not match.", "password_mismatch", "confirm_password")
    except UserError as exc:
        return error(exc.code, exc.message, 400, {"field": "full_name"})
    except InvalidIdentity as exc:
        return _field_error(exc)
    if A().users.find_by_username(username):
        return error("username_taken", "That username is already taken.", 409, {"field": "username"})
    if A().users.find_by_email(email):
        return error("email_taken", "An account with that email address already exists.", 409, {"field": "email"})
    password_hash = A().passwords.hash(password)
    persistent = body.get("remember") is True

    def make_session(uid, conn):
        return A().sessions.create(uid, persistent, request.headers.get("User-Agent"), conn=conn)
    try:
        uid, session = A().users.create(username, email, password_hash, fields, session_factory=make_session, activity=A().activity)
    except Taken as exc:                                                           # lost a race with a simultaneous registration
        return error(f"{exc.field}_taken", "That username is already taken." if exc.field == "username" else "An account with that email address already exists.", 409, {"field": exc.field})
    token_value, sid, expires = session
    g.set_cookie = (token_value, expires, persistent)
    A().audit.log("account_created", "ok", actor=uid, ip_key=ip_key, details={"method": "password"})
    return _session_response(uid, sid, 201)


# ------------------------------------------------------------------------------------------------ login
@bp.post("/api/auth/login")
def login():
    body = _json()
    if body is None:
        return error("invalid_json", "Send a JSON body.", 400)
    identifier, password = normalize_identifier(body.get("identifier")), body.get("password")
    ip_key = client_ip_key()
    user = A().users.find_by_identifier(identifier) if identifier and len(identifier) <= 254 else None
    # one failure budget PER ACCOUNT: the username and the e-mail address of the same account share it (otherwise the budget could be used twice). Unknown identifiers
    # get a budget keyed on the typed value, which behaves identically, so the limit itself reveals nothing.
    id_key = A().keys.identifier_key(user["id"] if user is not None else (identifier or "-"))
    limiter = A().limiter
    for bucket, key, limit in (("login_fail_ip", ip_key, _cfg("LOGIN_FAILS_PER_15MIN_IP", 30)), ("login_fail_id", id_key, _cfg("LOGIN_FAILS_PER_15MIN_ID", 8))):
        blocked, retry = limiter.blocked(bucket, key, limit, 900)
        if blocked:
            A().audit.log("login_rate_limited", "denied", ip_key=ip_key, details={"scope": bucket})
            return rate_limited(RateLimited(retry, bucket))
    usable = isinstance(password, str) and 0 < len(password) <= MAX_SECRET_LEN
    can_check = bool(usable and user is not None and user["status"] == "active" and user["password_hash"])
    good = can_check and A().passwords.verify(user["password_hash"], password)
    if not can_check:
        A().passwords.burn(password if usable else "")                              # the same hashing cost whether or not the account exists / can sign in
    if not good:
        limiter.record("login_fail_ip", ip_key)
        limiter.record("login_fail_id", id_key)
        A().audit.log("login_failed", "denied", ip_key=ip_key)                      # no identifier, no password in the audit trail
        return error("invalid_credentials", INVALID_LOGIN, 401)
    if A().passwords.needs_rehash(user["password_hash"]):                          # parameters were raised since this hash was made
        A().users.set_password(user["id"], A().passwords.hash(password))
    persistent = body.get("remember") is True
    now = time.time()
    with A().db.tx() as c:
        token, sid, expires = A().sessions.create(user["id"], persistent, request.headers.get("User-Agent"), conn=c)
        c.execute("UPDATE users SET last_login_at=? WHERE id=?", (now, user["id"]))
        A().activity.record(user["id"], "login", {"method": "password"}, conn=c)
    g.set_cookie = (token, expires, persistent)
    A().audit.log("login", "ok", actor=user["id"], ip_key=ip_key, details={"remember": persistent})
    return _session_response(user["id"], sid)


@bp.get("/api/auth/me")
def me():
    if g.user is None:
        return ok({"authenticated": False})
    s = g.session
    return ok({"authenticated": True, "user": A().users.serialize(g.user["id"]), "csrf_token": A().keys.csrf(s["id"]),
               "session": {"expires_at": s["expires_at"], "idle_expires_at": s["idle_expires_at"], "persistent": bool(s["persistent"])}})


@bp.post("/api/auth/logout")
def logout():
    if g.user is not None:
        A().sessions.revoke(g.session["id"])
        A().activity.record(g.user["id"], "logout")
        A().audit.log("logout", "ok", actor=g.user["id"], ip_key=client_ip_key())
    g.clear_cookie, g.set_cookie = True, None
    return ok({"authenticated": False})


@bp.post("/api/auth/logout-all")
@login_required
def logout_all():
    n = A().sessions.revoke_all(current_user_id(), except_session=g.session["id"])
    A().activity.record(current_user_id(), "session_revoked", {"count": n})
    return ok({"revoked": n})


@bp.post("/api/auth/session/refresh")
@login_required
def refresh():
    new = A().sessions.rotate_now(g.session["id"])
    if new is None:
        return error("not_authenticated", "Sign in to continue.", 401)
    g.set_cookie = (new, g.session["expires_at"], bool(g.session["persistent"]))
    return ok({"refreshed": True, "expires_at": g.session["expires_at"]})


@bp.get("/api/auth/sessions")
@login_required
def sessions():
    items = A().sessions.list_for_user(current_user_id())
    return ok({"items": [{"current": s["id"] == g.session["id"], "created_at": s["created_at"], "last_seen_at": s["last_seen_at"], "persistent": bool(s["persistent"]),
                          "device": (s["user_agent"] or "")[:80]} for s in items]})
