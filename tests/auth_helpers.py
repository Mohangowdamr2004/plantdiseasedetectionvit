"""Helpers for the account-system tests (username / e-mail + password sign-in)."""

from pathlib import Path

from flask import Flask

from backend.auth import init_auth
from backend.config import Config
from backend.utils.responses import error

PASSWORD = "Correct-Horse-9-Battery"
CHEAP_HASH = dict(PASSWORD_TIME_COST=1, PASSWORD_MEMORY_KIB=8, PASSWORD_PARALLELISM=1)       # real Argon2id, just cheap, so the suite stays fast


def make_app(tmp_path, **overrides):
    """A minimal Flask app with ONLY the account system (fast: no ML models)."""
    app = Flask("plantify-auth-test")
    app.config.from_object(Config)
    app.config.update(TESTING=True, SECRET_KEY="test-secret-key-not-for-production", HISTORY_DB=Path(tmp_path) / "app.db", APP_DB=None, USER_FILES_DIR=None,
                      CORS_ORIGINS=["http://localhost:5173"], SESSION_COOKIE_SECURE=False, REQUIRE_AUTH_FOR_ANALYSIS=False,
                      LOGIN_FAILS_PER_15MIN_IP=500, LOGIN_FAILS_PER_15MIN_ID=500, REGISTER_PER_HOUR_IP=500, **CHEAP_HASH)
    app.config.update(overrides)
    init_auth(app, crops_provider=lambda: ["Apple", "Tomato", "Potato", "Corn (maize)"])

    @app.errorhandler(404)
    def nf(_):
        return error("not_found", "not found", 404)

    return app


class Client:
    """A test client that behaves like the SPA: keeps cookies, remembers the CSRF token and sends it on unsafe requests."""

    def __init__(self, app, ip="198.51.100.10"):
        self.app, self.c, self.csrf, self.ip = app, app.test_client(), None, ip

    def req(self, method, path, json=None, csrf=True, headers=None, **kw):
        h = dict(headers or {})
        if csrf and self.csrf:
            h.setdefault("X-CSRF-Token", self.csrf)
        return self.c.open(path, method=method, json=json, headers=h, environ_overrides={"REMOTE_ADDR": self.ip}, **kw)

    def get(self, path, **kw):
        return self.req("GET", path, **kw)

    def post(self, path, json=None, **kw):
        return self.req("POST", path, json=json, **kw)

    def patch(self, path, json=None, **kw):
        return self.req("PATCH", path, json=json, **kw)

    def delete(self, path, **kw):
        return self.req("DELETE", path, **kw)

    def refresh_csrf(self):
        d = self.get("/api/auth/me").get_json()["data"]
        self.csrf = d.get("csrf_token")
        return d

    def cookie(self, name="plantify_session"):
        c = self.c.get_cookie(name)
        return c.value if c else None


def names(who):
    """('farmer', 'farmer@example.com') from either an e-mail address or a bare username."""
    return (who.split("@")[0], who) if "@" in who else (who, f"{who}@example.com")


def register(app, who="farmer@example.com", name="Asha Kumar", client=None, password=PASSWORD, remember=False, **profile):
    """Registers through the HTTP API and returns the signed-in Client. `who` is an e-mail address (the username is its local part) or a username."""
    username, email = names(who)
    cl = client or Client(app)
    r = cl.post("/api/auth/register", {"full_name": name, "username": username, "email": email, "password": password, "confirm_password": password, "remember": remember, **profile})
    assert r.status_code == 201, r.get_json()
    cl.csrf = r.get_json()["data"]["csrf_token"]
    return cl


def login(app, who, password=PASSWORD, client=None, remember=False):
    cl = client or Client(app)
    r = cl.post("/api/auth/login", {"identifier": who, "password": password, "remember": remember})
    assert r.status_code == 200, r.get_json()
    cl.csrf = r.get_json()["data"]["csrf_token"]
    return cl
