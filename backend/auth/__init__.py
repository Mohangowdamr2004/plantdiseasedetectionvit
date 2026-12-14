"""
backend.auth -- accounts with username / e-mail + password sign-in (Argon2id), server-side sessions, CSRF protection, failed-login throttling, per-user data services.

`init_auth(app)` migrates the application database, builds the services (kept in app.extensions["plantify_auth"]), installs the request hooks and registers the
account blueprints. The anonymous (X-Client-Id) endpoints of the original API are untouched.

Request pipeline for every /api/ request (see `load_session`):
  1. unsafe methods (POST/PUT/PATCH/DELETE) carrying an Origin header must come from this site or an allowed origin (blocks cross-site form posts / login CSRF);
  2. the session cookie (if any) is resolved -> g.user / g.session; an invalid cookie is cleared;
  3. an unsafe request that carries a valid session must also present the matching X-CSRF-Token header (the token is delivered by GET /api/auth/me, which a
     cross-site page cannot read);
  4. the cookie is re-issued when the session value was rotated.
"""

import logging
import re
import time
from functools import wraps
from types import SimpleNamespace
from urllib.parse import urlparse

from flask import current_app, g, request

from backend.auth.activity import Activity, Audit
from backend.auth.passwords import PasswordService
from backend.auth.security import Keys, RateLimiter
from backend.auth.sessions import SessionService
from backend.auth.users import UserService
from backend.db import Database
from backend.db.migrate import migrate
from backend.services.user_data import UserData
from backend.utils.responses import error

log = logging.getLogger("plantify.auth")
UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}


class RedactingFilter(logging.Filter):
    """Defence in depth for log files: e-mail addresses, 'plantify_session=' cookie values, Argon2 hashes and 'password=' style values are masked if they ever reach a log record."""
    PATTERNS = [(re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "<email>"), (re.compile(r"(plantify_session=)[^;\s]+"), r"\1<redacted>"),
                (re.compile(r"\$argon2[a-z]*\$[^\s'\"]+"), "<password-hash>"), (re.compile(r"(?i)((?:pass(?:word|wd)?|pwd)['\"]?\s*[:=]\s*['\"]?)[^\s,'\"&}]+"), r"\1<redacted>")]

    def filter(self, record):
        try:
            msg = record.getMessage()
            for rx, sub in self.PATTERNS:
                msg = rx.sub(sub, msg)
            record.msg, record.args = msg, None
        except Exception:  # noqa: BLE001
            pass
        return True


def A():
    return current_app.extensions["plantify_auth"]


def client_ip_key():
    return A().keys.ip_key(request.remote_addr)


def init_auth(app, crops_provider=None, extra_cleanup=None):
    cfg = app.config
    db_path = cfg.get("APP_DB") or cfg["HISTORY_DB"]
    migrate(db_path, log=lambda m: app.logger.info(m))
    db = Database(db_path)
    from pathlib import Path
    files_dir = Path(cfg.get("USER_FILES_DIR") or Path(db_path).parent / "user_files")
    keys = Keys(cfg["SECRET_KEY"])
    limiter, audit, activity = RateLimiter(db), Audit(db), Activity(db)
    passwords = PasswordService(cfg.get("PASSWORD_TIME_COST", 3), cfg.get("PASSWORD_MEMORY_KIB", 65536), cfg.get("PASSWORD_PARALLELISM", 4))
    sessions = SessionService(db, keys, cfg)
    users = UserService(db, files_dir, crops_provider or (lambda: []))
    app.extensions["plantify_auth"] = SimpleNamespace(db=db, keys=keys, passwords=passwords, limiter=limiter, audit=audit, activity=activity, sessions=sessions,
                                                      users=users, data=UserData(db, files_dir / "images"), files_dir=files_dir, extra_cleanup=extra_cleanup)
    for handler in logging.getLogger().handlers:
        handler.addFilter(RedactingFilter())
    if int(cfg.get("TRUSTED_PROXY_COUNT", 0)) > 0:
        from werkzeug.middleware.proxy_fix import ProxyFix
        n = int(cfg["TRUSTED_PROXY_COUNT"])
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=n, x_proto=n, x_host=n)

    @app.before_request
    def load_session():
        g.user = g.session = None
        g.set_cookie = g.clear_cookie = None
        if not request.path.startswith("/api/"):
            return None
        if request.method in UNSAFE and not _origin_allowed():
            return error("origin_not_allowed", "This request came from an origin that is not allowed.", 403)
        token = request.cookies.get(cfg_cookie_name())
        if token:
            res = A().sessions.resolve(token)
            if res is None:
                g.clear_cookie = True
            else:
                session, user, new_token = res
                if user["status"] != "active":
                    g.clear_cookie = True
                else:
                    g.session, g.user = session, user
                    if new_token:
                        g.set_cookie = (new_token, session["expires_at"], bool(session["persistent"]))
        if g.session is not None and request.method in UNSAFE:
            sent = request.headers.get("X-CSRF-Token", "")
            from backend.auth.security import safe_equal
            if not sent or not safe_equal(sent, A().keys.csrf(g.session["id"])):
                return error("csrf_failed", "The security token is missing or invalid. Reload the page and try again.", 403)
        return None

    @app.after_request
    def session_cookie(resp):
        if getattr(g, "set_cookie", None):
            value, expires, persistent = g.set_cookie
            # "remember me" -> a persistent cookie that lives as long as the session; otherwise a browser-session cookie (gone when the browser closes)
            resp.set_cookie(cfg_cookie_name(), value, max_age=max(60, int(expires - time.time())) if persistent else None, httponly=True, samesite="Lax",
                            secure=bool(app.config.get("SESSION_COOKIE_SECURE")), path="/")
        elif getattr(g, "clear_cookie", None):
            resp.delete_cookie(cfg_cookie_name(), path="/", samesite="Lax", httponly=True, secure=bool(app.config.get("SESSION_COOKIE_SECURE")))
        return resp

    from backend.routes import account_routes, admin_routes, auth_routes, me_routes
    for module in (auth_routes, account_routes, me_routes, admin_routes):
        app.register_blueprint(module.bp)
    try:                                            # opportunistic retention sweep: cheap, bounded, never blocks start-up
        purge_expired(app)
    except Exception:  # noqa: BLE001
        app.logger.exception("retention sweep failed")


def cfg_cookie_name():
    return current_app.config.get("SESSION_COOKIE_NAME", "plantify_session")


def _origin_allowed():
    origin = request.headers.get("Origin")
    if not origin:
        return True
    if origin == "null":
        return False
    try:
        o = urlparse(origin)
    except ValueError:
        return False
    same = f"{o.scheme}://{o.netloc}" == request.host_url.rstrip("/")
    return same or origin in current_app.config.get("CORS_ORIGINS", [])


def purge_expired(app):
    """Data-retention sweep (see docs/V7_DATABASE_ARCHITECTURE.md): expired sessions / rate-limit events, and records past their retention."""
    with app.app_context():
        a = A()
        out = {"sessions": a.sessions.purge(), "rate_limit_events": a.limiter.purge()}
        now = time.time()
        act_days = int(app.config.get("ACTIVITY_RETENTION_DAYS", 365))
        audit_days = int(app.config.get("AUDIT_RETENTION_DAYS", 400))
        with a.db.tx() as c:
            out["activity"] = c.execute("DELETE FROM user_activity WHERE created_at<?", (now - act_days * 86400,)).rowcount
            out["audit"] = c.execute("DELETE FROM audit_log WHERE at<?", (now - audit_days * 86400,)).rowcount
        return out


# ---------------------------------------------------------------------------------------------------- decorators
def login_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if g.get("user") is None:
            return error("not_authenticated", "Sign in to continue.", 401)
        return fn(*a, **kw)
    return wrapper


def admin_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if g.get("user") is None:
            return error("not_authenticated", "Sign in to continue.", 401)
        if g.user["role"] != "admin":
            A().audit.log("admin_access_denied", "denied", actor=g.user["id"], ip_key=client_ip_key(), details={"path": request.path[:80]})
            return error("forbidden", "You do not have permission to do that.", 403)
        return fn(*a, **kw)
    return wrapper


def current_user_id():
    return g.user["id"]
