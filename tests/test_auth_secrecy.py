"""No password, hash, cookie or address reaches a log, the audit trail, the activity timeline or an error body; configuration hygiene; the removed OTP / SMTP surface."""

import logging
import re
import sqlite3
from pathlib import Path

import pytest

from tests.auth_helpers import PASSWORD, Client, login, make_app, register

EMAIL = "farmer@example.com"
NEW = "Second-Secret-Pass-42"
ROOT = Path(__file__).resolve().parents[1]


def test_no_password_hash_cookie_or_address_appears_in_logs_audit_or_activity(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    a = make_app(tmp_path)
    cl = register(a, EMAIL, name="Asha")
    cookie = cl.cookie()
    Client(a).post("/api/auth/login", {"identifier": "farmer", "password": "wrong-password-1"})
    cl.get("/api/auth/me")
    cl.post("/api/auth/logout")
    cl2 = login(a, EMAIL)
    cl2.patch("/api/account/profile", {"full_name": "Asha K"})
    cl2.patch("/api/account/identity", {"username": "asha.k", "email": "asha.k@example.com", "current_password": PASSWORD})
    assert cl2.post("/api/account/password", {"current_password": PASSWORD, "new_password": NEW, "confirm_password": NEW}).status_code == 200
    stored_hash = sqlite3.connect(a.config["HISTORY_DB"]).execute("SELECT password_hash FROM users").fetchone()[0]
    log_text = "\n".join(r.getMessage() for r in caplog.records)
    for secret in (PASSWORD, NEW, "wrong-password-1", stored_hash, cookie, cl2.cookie(), cl.csrf, EMAIL, "asha.k@example.com"):
        assert secret not in log_text, "a secret reached the log"
    conn = sqlite3.connect(a.config["HISTORY_DB"])
    for table, cols in (("audit_log", "details_json||target_id||action||outcome"), ("user_activity", "details_json||event_type")):
        blob = "\n".join(r[0] or "" for r in conn.execute(f"SELECT {cols} FROM {table}"))
        assert "@" not in blob and "farmer" not in blob and "asha.k" not in blob and "argon2" not in blob
        for secret in (PASSWORD, NEW, "wrong-password-1"):
            assert secret not in blob
    dump = "\n".join(conn.iterdump())
    assert PASSWORD not in dump and NEW not in dump and "wrong-password-1" not in dump and cookie not in dump       # only hashes are stored


def test_redacting_filter_masks_emails_cookies_hashes_and_password_values():
    from backend.auth import RedactingFilter
    msg = ("mail to jo.k@example.com cookie plantify_session=abcDEF123; hash $argon2id$v=19$m=65536,t=3,p=4$c2FsdA$aGFzaA done "
           "body {'password': 'hunter2-hunter2', 'current_password': 'oldpass-oldpass'} form password=plainpass123&x=1")
    rec = logging.LogRecord("x", logging.INFO, "f", 1, msg, None, None)
    RedactingFilter().filter(rec)
    for leaked in ("example.com", "abcDEF123", "c2FsdA", "hunter2", "oldpass", "plainpass123"):
        assert leaked not in rec.msg, leaked
    assert "<email>" in rec.msg and "<password-hash>" in rec.msg and "<redacted>" in rec.msg


def test_error_bodies_never_echo_the_submitted_credentials_or_internals(tmp_path):
    a = make_app(tmp_path)
    cl = Client(a)
    bodies = [cl.post("/api/auth/login", {"identifier": EMAIL, "password": "wrong-password-1"}),
              cl.post("/api/auth/register", {"full_name": "A", "username": "ab", "email": EMAIL, "password": "tiny-pw", "confirm_password": "other-pw"}),
              cl.post("/api/auth/register", {"full_name": "A", "username": "farmer", "email": "bad", "password": PASSWORD, "confirm_password": PASSWORD}),
              cl.get("/api/me/predictions/nonexistent"), cl.post("/api/auth/login", data="{bad", content_type="application/json")]
    for r in bodies:
        text = r.get_data(as_text=True)
        assert "Traceback" not in text and "sqlite" not in text.lower() and "wrong-password-1" not in text and "tiny-pw" not in text and PASSWORD not in text


def test_sql_injection_payloads_are_treated_as_plain_data(tmp_path):
    a = make_app(tmp_path)
    register(a, EMAIL)
    for payload in ("' OR '1'='1", "farmer' --", "farmer'; DROP TABLE users; --", "\" OR 1=1 --", "farmer@example.com' OR '1'='1"):
        assert Client(a).post("/api/auth/login", {"identifier": payload, "password": PASSWORD}).status_code == 401, payload
        assert Client(a).post("/api/auth/login", {"identifier": "farmer", "password": payload}).status_code == 401, payload
        r = Client(a).post("/api/auth/register", {"full_name": payload, "username": payload, "email": payload, "password": PASSWORD, "confirm_password": PASSWORD})
        assert r.status_code == 400, payload
    conn = sqlite3.connect(a.config["HISTORY_DB"])
    assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1 and conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    cl = login(a, EMAIL)
    assert cl.patch("/api/account/identity", {"username": "x'; DROP TABLE users;--", "current_password": PASSWORD}).status_code == 400
    assert cl.patch("/api/account/profile", {"full_name": "Robert'); DROP TABLE users;--"}).status_code == 200        # a legal name is stored literally
    assert conn.execute("SELECT full_name FROM users").fetchone()[0] == "Robert'); DROP TABLE users;--" and conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1


# ------------------------------------------------------------------------------------------------ configuration hygiene
def test_dotenv_file_supplies_settings_but_real_environment_wins(tmp_path, monkeypatch):
    from backend.config import _load_dotenv
    f = tmp_path / ".env"
    f.write_text("# comment\nPLANTIFY_TEST_A=from-file\nPLANTIFY_TEST_B = \"quoted value\"\nPLANTIFY_TEST_C=from-file\nPLANTIFY_TEST_EMPTY=\nnot a pair\n", encoding="utf-8")
    monkeypatch.setenv("PLANTIFY_TEST_C", "from-environment")
    for k in ("PLANTIFY_TEST_A", "PLANTIFY_TEST_B", "PLANTIFY_TEST_EMPTY"):
        monkeypatch.delenv(k, raising=False)
    _load_dotenv(f)
    import os
    assert os.environ["PLANTIFY_TEST_A"] == "from-file" and os.environ["PLANTIFY_TEST_B"] == "quoted value"
    assert os.environ["PLANTIFY_TEST_C"] == "from-environment" and "PLANTIFY_TEST_EMPTY" not in os.environ
    _load_dotenv(tmp_path / "missing.env")                                                  # a missing file is not an error
    for k in ("PLANTIFY_TEST_A", "PLANTIFY_TEST_B"):
        os.environ.pop(k, None)


def test_dotenv_strips_inline_comments_but_keeps_quoted_hashes(tmp_path, monkeypatch):
    import os
    from backend.config import _load_dotenv
    f = tmp_path / ".env"
    f.write_text('A_T=starttls # a comment\nB_T=1        # keep this\nC_T="pa#ss word"\nD_T=\'pa#ss\'  # c\nE_T=pa#ss\nF_T=# only a comment\nG_T=plain\n', encoding="utf-8")
    names = ("A_T", "B_T", "C_T", "D_T", "E_T", "F_T", "G_T")
    for n in names:
        monkeypatch.delenv(n, raising=False)
    _load_dotenv(f)
    assert os.environ["A_T"] == "starttls" and os.environ["B_T"] == "1" and os.environ["C_T"] == "pa#ss word" and os.environ["D_T"] == "pa#ss" and os.environ["G_T"] == "plain"
    assert "F_T" not in os.environ
    for n in names:
        os.environ.pop(n, None)


def test_env_example_has_no_mail_settings_no_secrets_and_loads_into_clean_values(tmp_path, monkeypatch):
    import os
    from backend.config import _load_dotenv
    text = (ROOT / "backend" / ".env.example").read_text(encoding="utf-8")
    lowered = text.lower()
    for word in ("smtp", "brevo", "twilio", "otp", "sms", "mail_", "email_provider"):
        assert word not in lowered.replace("e-mail", "").replace("e-mail", ""), word
    values = {l.split("=", 1)[0]: l.split("=", 1)[1].split("#")[0].strip() for l in text.splitlines() if l.startswith("PLANTIFY_")}
    assert {"PLANTIFY_ENV", "PLANTIFY_SECRET_KEY", "PLANTIFY_COOKIE_SECURE", "PLANTIFY_CORS_ORIGINS"} <= set(values)
    assert values["PLANTIFY_SECRET_KEY"] == ""                                               # the template contains no secret
    f = tmp_path / ".env"
    f.write_text(text, encoding="utf-8")
    for k in values:
        monkeypatch.delenv(k, raising=False)
    _load_dotenv(f)
    try:
        assert os.environ["PLANTIFY_COOKIE_SECURE"] == "1" and os.environ["PLANTIFY_ENV"] == "production"
        assert all("#" not in os.environ[k] for k in values if k in os.environ)
    finally:
        for k in values:
            os.environ.pop(k, None)


def test_no_credential_is_hardcoded_in_the_source():
    bad = []
    for p in list((ROOT / "backend").rglob("*.py")) + list((ROOT / "frontend-react" / "src").rglob("*.js*")):
        if "__pycache__" in p.parts:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"""(?i)(password|auth_token|secret_key|api[_-]?key|account_sid)\s*[:=]\s*["'][A-Za-z0-9/+_\-]{12,}["']""", text):
            if "test" not in p.parts:
                bad.append((p.relative_to(ROOT).as_posix(), m.group(0)[:50]))
        if re.search(r"AC[0-9a-f]{32}", text) or re.search(r"SG\.[A-Za-z0-9_\-]{20,}", text) or re.search(r"xkeysib-[A-Za-z0-9]{20,}", text) or re.search(r"xsmtpsib-[A-Za-z0-9]{20,}", text):
            bad.append((p.relative_to(ROOT).as_posix(), "provider key pattern"))
    assert bad == []


# ------------------------------------------------------------------------------------------------ the one-time-code / mail / phone surface is gone
def test_no_otp_smtp_brevo_twilio_sms_or_phone_authentication_remains_in_the_product_code():
    pattern = re.compile(r"(?i)\botp\b|smtp|brevo|twilio|\bsms\b|verification[ _-]code|email[ _-]verification|e\.164|dev_sink|delivery_not_configured|email_verified|signup_token")
    files = [p for p in (ROOT / "backend").rglob("*") if p.suffix in (".py", ".sql", ".example", ".txt", ".json") and "__pycache__" not in p.parts and "instance" not in p.parts
             and not p.name.startswith("analysis_config") and p.name not in ("rag_topic_detector.json", "kb_sources.json", "kb_proposed_corrections.json", "model_registry.json")
             and "rag_store" not in p.parts and "validation_artifacts" not in p.parts and "reference_images" not in p.parts and "guidance" not in p.parts]
    files += [p for p in (ROOT / "frontend-react" / "src").rglob("*") if p.suffix in (".js", ".jsx", ".css") and "test" not in p.parts]
    files += [ROOT / "start_backend.bat", ROOT / "start_plantify.bat", ROOT / "stop_plantify.bat"] + [p for p in (ROOT / "scripts").glob("*") if p.is_file()]
    offenders = []
    for p in files:
        if p.name.startswith(("0002_", "0003_", "0004_")) or not p.is_file():
            continue                                                                         # the HISTORY of the schema (0002/0003) and the migration that removes it (0004) may name it
        text = p.read_text(encoding="utf-8", errors="ignore")
        if pattern.search(text):
            offenders.append(f"{p.relative_to(ROOT).as_posix()}: {pattern.search(text).group(0)}")
    assert offenders == []


def test_the_removed_modules_configuration_and_dependencies_are_gone():
    import importlib
    for name in ("otp", "delivery", "dev_sink", "contacts"):
        assert not (ROOT / "backend" / "auth" / f"{name}.py").exists()
        with pytest.raises(ImportError):
            importlib.import_module(f"backend.auth.{name}")
    from backend.config import Config
    assert not [k for k in dir(Config) if k.isupper() and re.search(r"SMTP|OTP|TWILIO|SMS|MAIL", k)]
    reqs = (ROOT / "backend" / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "argon2" in reqs and "twilio" not in reqs and "sendgrid" not in reqs and "yagmail" not in reqs
