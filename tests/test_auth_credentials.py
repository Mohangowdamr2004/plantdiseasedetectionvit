"""Username / e-mail + password authentication: registration, validation, uniqueness, hashing, login, brute-force limits, enumeration, removed OTP surface."""

import json
import sqlite3
import time

import pytest

from tests.auth_helpers import CHEAP_HASH, PASSWORD, Client, login, make_app, register

EMAIL = "farmer@example.com"


@pytest.fixture()
def app(tmp_path):
    return make_app(tmp_path)


def db(app):
    return sqlite3.connect(app.config["HISTORY_DB"])


def reg_body(**kw):
    body = {"full_name": "Asha Kumar", "username": "asha", "email": "asha@example.com", "password": PASSWORD, "confirm_password": PASSWORD}
    body.update(kw)
    return body


def do_register(app, ip="198.51.100.10", **kw):
    return Client(app, ip).post("/api/auth/register", reg_body(**kw))


def err(resp):
    return resp.get_json()["error"]


# ------------------------------------------------------------------------------------------------ registration
def test_registration_creates_the_account_and_signs_the_user_in_immediately(app):
    cl = Client(app)
    r = cl.post("/api/auth/register", reg_body())
    assert r.status_code == 201
    data = r.get_json()["data"]
    assert data["authenticated"] is True and data["csrf_token"]
    u = data["user"]
    assert (u["username"], u["email"], u["full_name"], u["role"], u["status"]) == ("asha", "asha@example.com", "Asha Kumar", "user", "active")
    assert u["created_at"] > 0 and u["has_password"] is True and u["profile"]["language"] == "en"
    assert cl.cookie() and cl.get("/api/auth/me").get_json()["data"]["authenticated"] is True      # no code, no e-mail, no extra step
    assert db(app).execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1


def test_registration_needs_no_email_verification_and_sends_nothing(app):
    import socket
    real = socket.socket.connect

    def no_network(self, *a, **k):
        raise AssertionError("registration tried to open a network connection")
    socket.socket.connect = no_network
    try:
        assert do_register(app).status_code == 201
    finally:
        socket.socket.connect = real


def test_the_response_and_everything_stored_never_contain_the_password_or_its_hash_in_the_clear(app):
    r = do_register(app)
    text = r.get_data(as_text=True)
    assert PASSWORD not in text and "password_hash" not in text and "argon2" not in text
    dump = "\n".join(db(app).iterdump())
    assert PASSWORD not in dump                                                              # not in any table (users, audit, activity, rate limits ...)
    h = db(app).execute("SELECT password_hash FROM users").fetchone()[0]
    assert h.startswith("$argon2id$") and PASSWORD not in h


@pytest.mark.parametrize("field,value,code", [
    ("full_name", "", "invalid_name"), ("full_name", "<b>x</b>", "invalid_name"), ("full_name", "x" * 101, "invalid_name"), ("full_name", None, "invalid_name"),
    ("username", "", "invalid_username"), ("username", "ab", "invalid_username"), ("username", "a" * 31, "invalid_username"), ("username", "has space", "invalid_username"),
    ("username", "bad!name", "invalid_username"), ("username", "-lead", "invalid_username"), ("username", "trail.", "invalid_username"), ("username", "dou..ble", "invalid_username"),
    ("username", "admin", "invalid_username"), ("username", "Root", "invalid_username"), ("username", "ü" * 5, "invalid_username"), ("username", 12345, "invalid_username"),
    ("email", "", "invalid_email"), ("email", "not-an-email", "invalid_email"), ("email", "a@b", "invalid_email"), ("email", "a b@c.de", "invalid_email"), ("email", None, "invalid_email"),
    ("password", "short1", "weak_password"), ("password", "x" * 129, "weak_password"), ("password", "password123", "weak_password"), ("password", "1234567890", "weak_password"),
    ("password", "aaaaaaaaaaaa", "weak_password"), ("password", "qwertyuiop", "weak_password"), ("password", None, "weak_password"), ("password", "asha-asha-asha", "weak_password"),
])
def test_every_field_is_validated_and_nothing_is_created_for_invalid_input(app, field, value, code):
    body = reg_body(**{field: value})
    if field == "password":
        body["confirm_password"] = value
    r = Client(app).post("/api/auth/register", body)
    assert r.status_code == 400 and err(r)["code"] == code, (field, value, r.get_json())
    assert err(r)["details"]["field"] in (field, "password", "full_name")
    assert db(app).execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0


def test_the_two_passwords_must_match(app):
    r = Client(app).post("/api/auth/register", reg_body(confirm_password=PASSWORD + "x"))
    assert r.status_code == 400 and err(r)["code"] == "password_mismatch" and err(r)["details"]["field"] == "confirm_password"
    assert Client(app).post("/api/auth/register", {k: v for k, v in reg_body().items() if k != "confirm_password"}).status_code == 400


def test_the_username_and_email_are_normalised(app):
    r = Client(app).post("/api/auth/register", reg_body(username="  Asha.K_1 ", email="  Asha@Example.COM "))
    assert r.status_code == 201
    assert r.get_json()["data"]["user"]["username"] == "asha.k_1" and r.get_json()["data"]["user"]["email"] == "asha@example.com"


def test_duplicate_username_is_refused_case_insensitively_and_creates_nothing(app):
    assert do_register(app).status_code == 201
    for name in ("asha", "ASHA", " Asha "):
        r = do_register(app, username=name, email="other@example.com")
        assert r.status_code == 409 and err(r)["code"] == "username_taken" and err(r)["details"]["field"] == "username"
    assert db(app).execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1


def test_duplicate_email_is_refused_case_insensitively_and_creates_nothing(app):
    assert do_register(app).status_code == 201
    for mail in ("asha@example.com", "ASHA@Example.com", " asha@example.com "):
        r = do_register(app, username="someone_else", email=mail)
        assert r.status_code == 409 and err(r)["code"] == "email_taken" and err(r)["details"]["field"] == "email"
    assert db(app).execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1


def test_a_registration_race_cannot_create_two_accounts(app, monkeypatch):
    """Both requests pass the pre-check, as two simultaneous ones would; the database's UNIQUE constraints decide."""
    from backend.auth.users import UserService
    monkeypatch.setattr(UserService, "find_by_username", lambda self, u: None)
    monkeypatch.setattr(UserService, "find_by_email", lambda self, e: None)
    assert do_register(app).status_code == 201
    r = do_register(app, email="second@example.com")
    assert r.status_code == 409 and err(r)["code"] == "username_taken"
    r = do_register(app, username="second")
    assert r.status_code == 409 and err(r)["code"] == "email_taken"
    assert db(app).execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1


def test_a_failed_validation_consumes_no_account_and_a_corrected_form_then_succeeds(app):
    cl = Client(app)
    assert cl.post("/api/auth/register", reg_body(password="weak")).status_code == 400
    assert cl.post("/api/auth/register", reg_body()).status_code == 201


def test_registration_is_rate_limited_per_client_address(tmp_path):
    a = make_app(tmp_path, REGISTER_PER_HOUR_IP=3)
    codes = [Client(a).post("/api/auth/register", reg_body(username=f"user{i}", email=f"u{i}@example.com")).status_code for i in range(5)]
    assert codes == [201, 201, 201, 429, 429]
    assert Client(a).post("/api/auth/register", reg_body(username="x" * 5, email="o@example.com")).status_code == 429
    other = Client(a, ip="203.0.113.77").post("/api/auth/register", reg_body(username="elsewhere", email="e@example.com"))
    assert other.status_code == 201                                                          # a different address is not affected
    limited = Client(a).post("/api/auth/register", reg_body())
    assert int(limited.headers["Retry-After"]) >= 1 and err(limited)["code"] == "rate_limited"


# ------------------------------------------------------------------------------------------------ hashing
def test_passwords_are_hashed_with_argon2id_salted_and_verifiable(app):
    do_register(app)
    do_register(app, username="twin", email="twin@example.com")                              # the same password again
    hashes = [r[0] for r in db(app).execute("SELECT password_hash FROM users ORDER BY created_at")]
    assert all(h.startswith("$argon2id$v=19$") for h in hashes) and hashes[0] != hashes[1]  # a per-password random salt
    ps = app.extensions["plantify_auth"].passwords
    assert ps.verify(hashes[0], PASSWORD) and not ps.verify(hashes[0], PASSWORD + "x") and not ps.verify(hashes[0], "") and not ps.verify(None, PASSWORD) and not ps.verify("garbage", PASSWORD)


def test_the_database_refuses_a_plaintext_password(app):
    do_register(app)
    c = db(app)
    for bad in (PASSWORD, "$2b$12$bcrypthashlookalike", "md5:abc"):
        with pytest.raises(sqlite3.IntegrityError):
            c.execute("UPDATE users SET password_hash=?", (bad,))


def test_production_strength_parameters_are_the_default(monkeypatch):
    from backend.config import Config
    assert (Config.PASSWORD_TIME_COST, Config.PASSWORD_MEMORY_KIB, Config.PASSWORD_PARALLELISM) == (3, 65536, 4)       # argon2-cffi / RFC 9106 low-memory profile


def test_a_hash_made_with_weaker_parameters_is_upgraded_at_the_next_login(tmp_path):
    a = make_app(tmp_path)
    register(a, EMAIL)
    old = db(a).execute("SELECT password_hash FROM users").fetchone()[0]
    a.extensions["plantify_auth"].passwords.__init__(time_cost=2, memory_kib=16, parallelism=1)                # "raise the cost"
    login(a, EMAIL)
    new = db(a).execute("SELECT password_hash FROM users").fetchone()[0]
    assert new != old and "m=16,t=2,p=1" in new
    login(a, EMAIL)                                                                          # and the upgraded hash still verifies


# ------------------------------------------------------------------------------------------------ login
def test_login_with_the_username_or_the_email_in_any_case(app):
    register(app, EMAIL)
    for ident in ("farmer", "FARMER", "  Farmer ", EMAIL, "FARMER@Example.COM"):
        cl = Client(app)
        r = cl.post("/api/auth/login", {"identifier": ident, "password": PASSWORD})
        assert r.status_code == 200 and r.get_json()["data"]["user"]["username"] == "farmer", ident
        assert cl.get("/api/auth/me").get_json()["data"]["authenticated"] is True
    assert db(app).execute("SELECT last_login_at FROM users").fetchone()[0] is not None


def test_the_password_is_case_sensitive(app):
    register(app, EMAIL)
    assert Client(app).post("/api/auth/login", {"identifier": "farmer", "password": PASSWORD.lower()}).status_code == 401


def test_every_kind_of_failure_gets_the_identical_generic_answer(app):
    register(app, EMAIL)
    register(app, "frozen@example.com")
    register(app, "legacy@example.com")
    with db(app) as c:
        c.execute("UPDATE users SET status='suspended' WHERE username='frozen'")
        c.execute("UPDATE users SET password_hash=NULL WHERE username='legacy'")             # an account from the one-time-code era: no password yet
    attempts = [("farmer", "wrong-password-1"), ("nobody", PASSWORD), ("nobody@example.com", PASSWORD), ("frozen", PASSWORD), ("legacy", PASSWORD), ("legacy", ""),
                ("", ""), ("farmer", None), (None, PASSWORD), ({"a": 1}, PASSWORD), ("farmer", "x" * 5000), ("x" * 5000, PASSWORD)]
    seen = set()
    for ident, pw in attempts:
        r = Client(app).post("/api/auth/login", {"identifier": ident, "password": pw})
        assert r.status_code == 401, (ident, pw)
        seen.add(json.dumps(r.get_json(), sort_keys=True))
    assert len(seen) == 1                                                                    # the same status, code and message: nothing reveals which part was wrong
    msg = json.loads(next(iter(seen)))["error"]
    assert msg["code"] == "invalid_credentials" and "farmer" not in msg["message"] and "suspend" not in msg["message"].lower()
    assert Client(app).post("/api/auth/login", data="not json", content_type="text/plain").status_code == 400


def test_a_failed_login_sets_no_cookie_and_signs_nobody_in(app):
    register(app, EMAIL)
    cl = Client(app)
    r = cl.post("/api/auth/login", {"identifier": "farmer", "password": "wrong-password-1"})
    assert cl.cookie() is None and not [h for h in r.headers.getlist("Set-Cookie") if h.startswith("plantify_session=") and "Max-Age=0" not in h and "01 Jan 1970" not in h]
    assert cl.get("/api/me/dashboard").status_code == 401


def test_a_suspended_account_cannot_sign_in_even_with_the_right_password(app):
    register(app, EMAIL)
    with db(app) as c:
        c.execute("UPDATE users SET status='suspended'")
    assert Client(app).post("/api/auth/login", {"identifier": "farmer", "password": PASSWORD}).status_code == 401


def test_every_login_takes_a_comparable_amount_of_hashing_work_whether_or_not_the_account_exists(app, monkeypatch):
    """Unknown, passwordless and suspended accounts are checked against a decoy hash, so response time does not reveal which accounts exist."""
    register(app, EMAIL)
    ps = app.extensions["plantify_auth"].passwords
    calls = []
    from argon2 import PasswordHasher
    real_verify = PasswordHasher.verify
    monkeypatch.setattr(PasswordHasher, "verify", lambda self, h, p: (calls.append(1), real_verify(self, h, p))[1])
    for ident, pw in (("farmer", "wrong-password-1"), ("nobody", "wrong-password-1")):
        calls.clear()
        Client(app).post("/api/auth/login", {"identifier": ident, "password": pw})
        assert len(calls) == 1, ident                                                         # exactly one Argon2 verification either way


def test_the_login_audit_trail_names_neither_the_identifier_nor_the_password(app):
    register(app, EMAIL)
    Client(app).post("/api/auth/login", {"identifier": "farmer@example.com", "password": "wrong-password-1"})
    login(app, EMAIL)
    blob = "\n".join(str(r) for r in db(app).execute("SELECT action, outcome, details_json, target_id, ip_key FROM audit_log"))
    assert "login_failed" in blob and "farmer" not in blob and "wrong-password-1" not in blob and PASSWORD not in blob and "198.51.100" not in blob


# ------------------------------------------------------------------------------------------------ brute-force protection
def test_repeated_failures_for_one_account_are_blocked_even_for_the_right_password(tmp_path):
    a = make_app(tmp_path, LOGIN_FAILS_PER_15MIN_ID=5)
    register(a, EMAIL)
    statuses = [Client(a).post("/api/auth/login", {"identifier": "farmer", "password": f"wrong-password-{i}"}).status_code for i in range(7)]
    assert statuses == [401] * 5 + [429] * 2
    r = Client(a).post("/api/auth/login", {"identifier": "farmer", "password": PASSWORD})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1 and err(r)["code"] == "rate_limited"        # the correct password does not bypass the limit
    for other_form in ("FARMER@example.com", "farmer@example.com", " Farmer "):
        assert Client(a).post("/api/auth/login", {"identifier": other_form, "password": PASSWORD}).status_code == 429       # the e-mail form of the same account shares the budget


def test_the_per_identifier_limit_does_not_affect_other_accounts(tmp_path):
    a = make_app(tmp_path, LOGIN_FAILS_PER_15MIN_ID=3)
    register(a, EMAIL)
    register(a, "bob@example.com")
    for i in range(4):
        Client(a).post("/api/auth/login", {"identifier": "farmer", "password": f"wrong-password-{i}"})
    assert Client(a).post("/api/auth/login", {"identifier": "bob", "password": PASSWORD}).status_code == 200


def test_the_per_address_limit_blocks_password_spraying_across_many_accounts(tmp_path):
    a = make_app(tmp_path, LOGIN_FAILS_PER_15MIN_IP=4)
    codes = [Client(a).post("/api/auth/login", {"identifier": f"user{i}", "password": "wrong-password-1"}).status_code for i in range(6)]
    assert codes == [401] * 4 + [429] * 2
    elsewhere = Client(a, ip="203.0.113.99").post("/api/auth/login", {"identifier": "user1", "password": "wrong-password-1"})
    assert elsewhere.status_code == 401                                                      # another client address is still served


def test_the_failure_window_expires(tmp_path):
    a = make_app(tmp_path, LOGIN_FAILS_PER_15MIN_ID=2)
    register(a, EMAIL)
    for i in range(2):
        Client(a).post("/api/auth/login", {"identifier": "farmer", "password": f"wrong-password-{i}"})
    assert Client(a).post("/api/auth/login", {"identifier": "farmer", "password": PASSWORD}).status_code == 429
    with db(a) as c:
        c.execute("UPDATE rate_limit_events SET ts = ts - 1000")                             # the failures are now older than 15 minutes
    assert Client(a).post("/api/auth/login", {"identifier": "farmer", "password": PASSWORD}).status_code == 200


def test_successful_logins_are_not_counted_against_the_limit(tmp_path):
    a = make_app(tmp_path, LOGIN_FAILS_PER_15MIN_ID=3, LOGIN_FAILS_PER_15MIN_IP=3)
    register(a, EMAIL)
    assert [Client(a).post("/api/auth/login", {"identifier": "farmer", "password": PASSWORD}).status_code for _ in range(10)] == [200] * 10


def test_the_limiter_stores_hashed_identifiers_never_the_raw_value(tmp_path):
    a = make_app(tmp_path)
    Client(a).post("/api/auth/login", {"identifier": "secret.person@example.com", "password": "wrong-password-1"})
    keys = " ".join(r[0] for r in db(a).execute("SELECT key FROM rate_limit_events"))
    assert "secret.person" not in keys and "198.51.100" not in keys and len(keys) > 60


# ------------------------------------------------------------------------------------------------ the one-time-code surface is gone
@pytest.mark.parametrize("method,path", [("GET", "/api/auth/methods"), ("POST", "/api/auth/register/start"), ("POST", "/api/auth/register/verify"), ("POST", "/api/auth/register/complete"),
                                         ("POST", "/api/auth/login/start"), ("POST", "/api/auth/login/verify"), ("POST", "/api/account/delete/start"), ("POST", "/api/account/delete/confirm"),
                                         ("POST", "/api/account/contacts/start"), ("POST", "/api/account/contacts/verify")])
def test_the_removed_one_time_code_endpoints_do_not_exist(app, method, path):
    cl = register(app, EMAIL)
    assert cl.req(method, path, json={"email": EMAIL, "code": "123456"}).status_code in (404, 405)


def test_there_is_no_otp_table_and_no_verification_column(app):
    c = db(app)
    tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert not ({"otp_challenges", "signup_tokens"} & tables)
    assert not {"email_verified_at", "phone", "phone_verified_at"} & {r[1] for r in c.execute("PRAGMA table_info(users)")}
    assert {"username", "password_hash", "password_changed_at"} <= {r[1] for r in c.execute("PRAGMA table_info(users)")}


def test_the_weak_hash_parameters_are_used_only_by_the_test_configuration():
    assert CHEAP_HASH["PASSWORD_MEMORY_KIB"] < 65536                                         # documents that the suite's cheap hashing is a test setting, not the product default
