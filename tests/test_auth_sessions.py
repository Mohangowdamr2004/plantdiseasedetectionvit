"""Sessions, cookies, CSRF, expiry, rotation, logout."""

import sqlite3
import time

import pytest

from tests.auth_helpers import PASSWORD, Client, login, make_app, register

EMAIL = "farmer@example.com"


@pytest.fixture()
def app(tmp_path):
    return make_app(tmp_path)


def db(app):
    return sqlite3.connect(app.config["HISTORY_DB"])


def _session_cookie_header(resp):
    return [h for h in resp.headers.getlist("Set-Cookie") if h.startswith("plantify_session=")][0]


def test_session_cookie_is_httponly_samesite_secure_and_opaque(tmp_path):
    a = make_app(tmp_path, SESSION_COOKIE_SECURE=True)
    cl = Client(a)
    done = cl.post("/api/auth/register", {"full_name": "A", "username": "farmer", "email": EMAIL, "password": PASSWORD, "confirm_password": PASSWORD})
    assert done.status_code == 201
    header = _session_cookie_header(done)
    assert "HttpOnly" in header and "SameSite=Lax" in header and "Secure" in header and "Path=/" in header
    token = header.split("=", 1)[1].split(";", 1)[0]
    assert len(token) >= 40
    stored = db(a).execute("SELECT token_hash FROM auth_sessions").fetchone()[0]
    assert token not in stored and len(stored) == 64                                        # only a hash is stored, never the cookie value
    assert "plantify_session" not in done.get_data(as_text=True) and token not in done.get_data(as_text=True)
    assert PASSWORD not in done.get_data(as_text=True) and "password_hash" not in done.get_data(as_text=True) and "argon2" not in done.get_data(as_text=True)


def test_a_normal_sign_in_is_a_browser_session_cookie_and_remember_me_is_a_persistent_one(app):
    plain = Client(app).post("/api/auth/register", {"full_name": "A", "username": "plain", "email": "plain@example.com", "password": PASSWORD, "confirm_password": PASSWORD})
    assert "Max-Age" not in _session_cookie_header(plain) and "Expires" not in _session_cookie_header(plain)             # gone when the browser closes
    kept = Client(app).post("/api/auth/login", {"identifier": "plain", "password": PASSWORD, "remember": True})
    header = _session_cookie_header(kept)
    assert "Max-Age=" in header and int(header.split("Max-Age=")[1].split(";")[0]) > 20 * 86400                          # ~30 days
    rows = dict(db(app).execute("SELECT persistent, expires_at - created_at FROM auth_sessions").fetchall())
    assert abs(rows[0] - app.config["SESSION_ABSOLUTE_SECONDS"]) < 2 and abs(rows[1] - app.config["REMEMBER_ABSOLUTE_SECONDS"]) < 2
    assert app.config["SESSION_ABSOLUTE_SECONDS"] <= 12 * 3600 and app.config["REMEMBER_ABSOLUTE_SECONDS"] <= 30 * 86400    # the documented ceilings


def test_a_remembered_session_keeps_its_longer_idle_window_and_stays_persistent_after_rotation(app):
    cl = register(app, EMAIL, remember=True)
    with db(app) as c:
        c.execute("UPDATE auth_sessions SET last_seen_at=?, rotated_at=?", (time.time() - 3600, time.time() - 3600))
    r = cl.get("/api/auth/me")
    assert r.get_json()["data"]["session"]["persistent"] is True
    assert "Max-Age=" in _session_cookie_header(r)                                           # the rotated cookie is still persistent
    idle = db(app).execute("SELECT idle_expires_at - last_seen_at FROM auth_sessions").fetchone()[0]
    assert abs(idle - app.config["REMEMBER_IDLE_SECONDS"]) < 5


def test_unsafe_requests_need_the_csrf_token_when_a_session_exists(app):
    cl = register(app, EMAIL)
    assert cl.patch("/api/account/profile", {"full_name": "New Name"}, csrf=False).status_code == 403
    assert cl.patch("/api/account/profile", {"full_name": "New Name"}, headers={"X-CSRF-Token": "wrong"}, csrf=False).get_json()["error"]["code"] == "csrf_failed"
    assert cl.patch("/api/account/profile", {"full_name": "New Name"}).status_code == 200
    assert cl.post("/api/auth/logout", csrf=False).status_code == 403                       # logout is protected too
    assert cl.get("/api/auth/me").get_json()["data"]["authenticated"] is True               # safe methods never need it


def test_csrf_token_is_per_session(app):
    a, b = register(app, EMAIL), register(app, "second@example.com")
    assert a.csrf != b.csrf
    assert a.patch("/api/account/profile", {"full_name": "x"}, headers={"X-CSRF-Token": b.csrf}, csrf=False).status_code == 403


def test_cross_site_origin_is_refused_for_unsafe_requests(app):
    cl = Client(app)
    register(app, EMAIL)
    body = {"identifier": EMAIL, "password": PASSWORD}
    r = cl.post("/api/auth/login", body, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and r.get_json()["error"]["code"] == "origin_not_allowed"    # login CSRF is blocked
    r = cl.post("/api/auth/login", body, headers={"Origin": "http://localhost:5173"})
    assert r.status_code == 200                                                              # the configured front-end origin is allowed
    r = Client(app).post("/api/auth/login", body, headers={"Origin": "null"})
    assert r.status_code == 403


def test_idle_and_absolute_expiry(app):
    cl = register(app, EMAIL)
    assert cl.get("/api/auth/me").get_json()["data"]["authenticated"]
    with db(app) as c:
        c.execute("UPDATE auth_sessions SET idle_expires_at=?", (time.time() - 1,))
    r = cl.get("/api/auth/me")
    assert r.get_json()["data"]["authenticated"] is False
    assert any(h.startswith("plantify_session=;") or "Expires=Thu, 01 Jan 1970" in h for h in r.headers.getlist("Set-Cookie"))   # the dead cookie is cleared
    assert cl.get("/api/me/dashboard").status_code == 401
    cl2 = register(app, "other@example.com")
    with db(app) as c:
        c.execute("UPDATE auth_sessions SET expires_at=? WHERE user_id=(SELECT id FROM users WHERE email='other@example.com')", (time.time() - 1,))
    assert cl2.get("/api/auth/me").get_json()["data"]["authenticated"] is False


def test_sliding_idle_window_is_extended_by_activity(app):
    cl = register(app, EMAIL)
    with db(app) as c:
        c.execute("UPDATE auth_sessions SET last_seen_at=?, idle_expires_at=?", (time.time() - 3600, time.time() + 60))
    cl.get("/api/auth/me")
    idle = db(app).execute("SELECT idle_expires_at FROM auth_sessions").fetchone()[0]
    assert idle > time.time() + 3600


def test_cookie_value_rotates_and_the_old_one_dies_after_the_grace_period(app):
    cl = register(app, EMAIL)
    old = cl.cookie()
    with db(app) as c:
        c.execute("UPDATE auth_sessions SET rotated_at=?", (time.time() - 3600,))
    r = cl.get("/api/auth/me")
    new = cl.cookie()
    assert new and new != old and r.get_json()["data"]["authenticated"]
    other = app.test_client()                                                                # a parallel request still carrying the OLD value is honoured for the grace period
    other.set_cookie("plantify_session", old, domain="localhost")
    assert other.get("/api/auth/me").get_json()["data"]["authenticated"] is True
    with db(app) as c:
        c.execute("UPDATE auth_sessions SET prev_valid_until=?", (time.time() - 1,))
    late = app.test_client()
    late.set_cookie("plantify_session", old, domain="localhost")
    assert late.get("/api/auth/me").get_json()["data"]["authenticated"] is False            # ...and is dead afterwards
    assert cl.get("/api/auth/me").get_json()["data"]["authenticated"] is True               # the current value keeps working


def test_explicit_refresh_rotates_the_cookie(app):
    cl = register(app, EMAIL)
    old = cl.cookie()
    assert cl.post("/api/auth/session/refresh").status_code == 200
    assert cl.cookie() != old and cl.get("/api/auth/me").get_json()["data"]["authenticated"]


def test_logout_revokes_the_session_server_side(app):
    cl = register(app, EMAIL)
    stolen = cl.cookie()
    assert cl.post("/api/auth/logout").status_code == 200
    replay = app.test_client()
    replay.set_cookie("plantify_session", stolen, domain="localhost")
    assert replay.get("/api/auth/me").get_json()["data"]["authenticated"] is False          # the old cookie is useless even if it was copied
    assert replay.get("/api/me/dashboard").status_code == 401


def test_logout_all_keeps_only_the_current_session(app):
    a = register(app, EMAIL)
    b = login(app, EMAIL)
    assert len(a.get("/api/auth/sessions").get_json()["data"]["items"]) == 2
    assert a.post("/api/auth/logout-all").get_json()["data"]["revoked"] == 1
    assert a.get("/api/auth/me").get_json()["data"]["authenticated"] is True
    assert b.get("/api/auth/me").get_json()["data"]["authenticated"] is False


def test_suspended_user_is_signed_out_immediately(app):
    cl = register(app, EMAIL)
    with db(app) as c:
        c.execute("UPDATE users SET status='suspended'")
    assert cl.get("/api/auth/me").get_json()["data"]["authenticated"] is False


def test_me_is_200_and_anonymous_without_a_session(app):
    r = Client(app).get("/api/auth/me")
    assert r.status_code == 200 and r.get_json()["data"] == {"authenticated": False}
