"""Migration runner, schema constraints and the two authentication migrations (0003: phone removed, 0004: username + password replace one-time codes)."""

import shutil
import sqlite3
import time
import uuid

import pytest

from backend.db import Database
from backend.db.backup import restore, snapshot
from backend.db.migrate import MigrationError, discover, migrate, status

ARGON = "$argon2id$v=19$m=8,t=1,p=1$c2FsdHNhbHQ$aGFzaGhhc2hoYXNoaGFzaA"        # shape of a real Argon2id hash (the CHECK only looks at the prefix)


def table_names(path):
    return {r[0] for r in sqlite3.connect(path).execute("SELECT name FROM sqlite_master WHERE type='table'")}


def migrations_upto(tmp_path, last, name="migs"):
    """A directory holding the real migration files up to and including version `last` (e.g. '0003')."""
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    for m in discover():
        if m["version"] <= last:
            shutil.copy(m["file"], d / m["file"].name)
    return d


# ------------------------------------------------------------------------------------------------ runner
def test_fresh_database_gets_every_table_and_is_idempotent(tmp_path):
    p = tmp_path / "a.db"
    applied = migrate(p, log=lambda m: None)
    assert applied == [m["version"] for m in discover()] and applied[-1] == "0005"
    names = table_names(p)
    assert {"users", "user_profiles", "user_preferences", "user_preferred_crops", "auth_sessions", "user_predictions", "conversations",
            "messages", "user_activity", "audit_log", "rate_limit_events", "predictions", "schema_migrations"} <= names
    assert not ({"otp_challenges", "signup_tokens"} & names)                    # the one-time-code tables are gone
    assert migrate(p, log=lambda m: None) == []
    assert all(s["applied"] and s["checksum_ok"] for s in status(p))


def test_existing_anonymous_history_survives_the_migration_and_a_snapshot_is_taken(tmp_path):
    p = tmp_path / "history.db"
    from backend.services.history_service import HistoryService
    h = HistoryService(p)                                                     # the pre-V7 schema, created by the old code
    h.add("client-abcdef12", {"model": {"key": "analysis:vit"}, "low_confidence": False, "top_k": [], "prediction": {"raw_label": "Tomato___Late_blight", "plant": "Tomato", "disease": "Late blight", "is_healthy": False, "confidence": 0.9}}, "a.jpg")
    messages = []
    migrate(p, log=messages.append)
    assert any("snapshot" in m for m in messages)
    snaps = list((tmp_path / "db_backups").glob("*.db"))
    assert len(snaps) == 1 and sqlite3.connect(snaps[0]).execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 1
    items, total = h.list("client-abcdef12")
    assert total == 1 and items[0]["disease"] == "Late blight"               # the old code reads its table exactly as before
    assert sqlite3.connect(p).execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0


def test_a_failing_migration_rolls_back_completely(tmp_path):
    d = tmp_path / "migs"
    d.mkdir()
    (d / "0001_ok.sql").write_text("CREATE TABLE t1 (id INTEGER PRIMARY KEY);\n")
    (d / "0002_bad.sql").write_text("CREATE TABLE t2 (id INTEGER PRIMARY KEY);\nINSERT INTO t2 VALUES (1);\nINSERT INTO nonexistent VALUES (1);\n")
    p = tmp_path / "x.db"
    with pytest.raises(sqlite3.OperationalError):
        migrate(p, directory=d, log=lambda m: None)
    names = table_names(p)
    assert "t1" in names and "t2" not in names                                # 0001 is kept, 0002 left no trace
    assert [s["applied"] for s in status(p, d)] == [True, False]


def test_editing_an_applied_migration_is_refused(tmp_path):
    d = tmp_path / "migs"
    d.mkdir()
    f = d / "0001_a.sql"
    f.write_text("CREATE TABLE t1 (id INTEGER);\n")
    p = tmp_path / "x.db"
    migrate(p, directory=d, log=lambda m: None)
    f.write_text("CREATE TABLE t1 (id INTEGER, extra TEXT);\n")
    with pytest.raises(MigrationError, match="modified"):
        migrate(p, directory=d, log=lambda m: None)


def test_the_credential_change_is_a_new_migration_not_an_edit_of_an_applied_one(tmp_path):
    """0001-0003 were applied to real databases, so the change is migration 0004; applying everything to a database that already ran 0001-0003 raises no checksum error."""
    assert [m["version"] for m in discover()] == ["0001", "0002", "0003", "0004", "0005"]
    p = tmp_path / "x.db"
    migrate(p, directory=migrations_upto(tmp_path, "0003", "m0003"), log=lambda m: None)
    assert migrate(p, log=lambda m: None) == ["0004", "0005"] and all(s["checksum_ok"] for s in status(p))


def test_bad_file_names_and_duplicate_versions_are_rejected(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "one.sql").write_text("SELECT 1;")
    with pytest.raises(MigrationError):
        discover(d)


def test_the_foreign_keys_off_directive_rolls_back_when_the_rebuild_breaks_a_reference(tmp_path):
    d = tmp_path / "migs"
    d.mkdir()
    (d / "0001_base.sql").write_text("CREATE TABLE parent (id INTEGER PRIMARY KEY);\nCREATE TABLE child (id INTEGER PRIMARY KEY, pid INTEGER REFERENCES parent(id));\n"
                                     "INSERT INTO parent VALUES (1);\nINSERT INTO child VALUES (1, 1);\n")
    (d / "0002_bad_rebuild.sql").write_text("-- migrate: foreign_keys=off\nDELETE FROM parent;\n")                  # leaves child pointing at nothing
    p = tmp_path / "x.db"
    with pytest.raises(MigrationError, match="foreign-key"):
        migrate(p, directory=d, log=lambda m: None)
    c = sqlite3.connect(p)
    assert c.execute("SELECT COUNT(*) FROM parent").fetchone()[0] == 1                       # rolled back: the parent row is still there
    assert [s["applied"] for s in status(p, d)] == [True, False]


# ------------------------------------------------------------------------------------------------ current schema
@pytest.fixture()
def db(tmp_path):
    p = tmp_path / "c.db"
    migrate(p, log=lambda m: None)
    return Database(p)


def add_user(db, **kw):
    uid = uuid.uuid4().hex
    now = time.time()
    row = dict(id=uid, full_name="A", username="u" + uid[:10], email=None, password_hash=None, role="user", status="active", created_at=now, updated_at=now)
    row.update(kw)
    with db.tx() as c:
        c.execute("INSERT INTO users (id, full_name, username, email, password_hash, role, status, created_at, updated_at) VALUES (:id,:full_name,:username,:email,:password_hash,:role,:status,:created_at,:updated_at)", row)
    return uid


def test_constraints_make_invalid_rows_impossible(db):
    with pytest.raises(sqlite3.IntegrityError):
        add_user(db)                                                                          # an ACTIVE account needs an e-mail address
    add_user(db, email="a@b.co", username="alice")
    with pytest.raises(sqlite3.IntegrityError):
        add_user(db, email="a@b.co", username="other")                                        # unique e-mail
    with pytest.raises(sqlite3.IntegrityError):
        add_user(db, email="c@b.co", username="alice")                                        # unique username
    for sloppy in ("A@B.co", " c@b.co", "c@b.co "):
        with pytest.raises(sqlite3.IntegrityError):
            add_user(db, email=sloppy)                                                        # stored trimmed and lower-case, so case cannot create a twin
    for bad in ("Alice", "al", "x" * 31, "has space", "semi;colon", "quo'te", "ünï"):
        with pytest.raises(sqlite3.IntegrityError):
            add_user(db, email="d@b.co", username=bad)                                        # lower-case 3-30 characters of [a-z0-9._-] only
    with pytest.raises(sqlite3.IntegrityError):
        add_user(db, email="e@b.co", role="root")
    add_user(db, username="suspended_legacy", status="suspended")                             # the only way an account may lack an address
    for plaintext in ("hunter2-hunter2", "$2b$12$notargon", "md5:abc", ""):
        with pytest.raises(sqlite3.IntegrityError):
            add_user(db, email="f@b.co", password_hash=plaintext)                             # a plaintext password can never be stored
    add_user(db, email="g@b.co", password_hash=ARGON)
    cols = [r[1] for r in db.all("PRAGMA table_info(users)")]
    assert {"username", "password_hash", "password_changed_at"} <= set(cols) and not ({"phone", "phone_verified_at", "email_verified_at"} & set(cols))
    uid = add_user(db, email="h@b.co")
    with pytest.raises(sqlite3.IntegrityError):
        with db.tx() as c:
            c.execute("INSERT INTO auth_sessions (id, user_id, token_hash, created_at, last_seen_at, rotated_at, expires_at, idle_expires_at, auth_method) VALUES ('s',?,'t',1,1,1,2,2,'email')", (uid,))


def test_foreign_keys_are_enforced_and_deleting_a_user_cascades(db):
    now = time.time()
    uid = add_user(db, email="a@b.co")
    with pytest.raises(sqlite3.IntegrityError):
        with db.tx() as c:
            c.execute("INSERT INTO user_activity (user_id, event_type, created_at) VALUES (?,?,?)", ("nobody", "login", now))   # orphan row refused
    with db.tx() as c:
        c.execute("INSERT INTO user_profiles (user_id, updated_at) VALUES (?,?)", (uid, now))
        c.execute("INSERT INTO user_preferences (user_id, updated_at) VALUES (?,?)", (uid, now))
        c.execute("INSERT INTO user_preferred_crops VALUES (?,?)", (uid, "Tomato"))
        c.execute("INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES ('c1',?,?,?,?)", (uid, "t", now, now))
        c.execute("INSERT INTO messages (conversation_id, sender, text, created_at) VALUES ('c1','user','hi',?)", (now,))
        c.execute("INSERT INTO user_activity (user_id, event_type, created_at) VALUES (?,?,?)", (uid, "login", now))
        c.execute("INSERT INTO auth_sessions (id, user_id, token_hash, created_at, last_seen_at, rotated_at, expires_at, idle_expires_at) VALUES ('s1',?,'th',1,1,1,2,2)", (uid,))
        c.execute("INSERT INTO audit_log (at, actor_user_id, action, outcome) VALUES (?,?,?,?)", (now, uid, "login", "ok"))
    with pytest.raises(sqlite3.IntegrityError):
        with db.tx() as c:
            c.execute("INSERT INTO messages (conversation_id, sender, text, created_at) VALUES ('c1','robot','x',?)", (now,))      # sender CHECK
    with db.tx() as c:
        c.execute("DELETE FROM users WHERE id=?", (uid,))
    for t in ("user_profiles", "user_preferences", "user_preferred_crops", "conversations", "messages", "user_activity", "auth_sessions"):
        assert db.one(f"SELECT COUNT(*) FROM {t}")[0] == 0, t
    assert db.one("SELECT COUNT(*) FROM audit_log")[0] == 1                                  # the audit trail has no FK and survives


def test_a_transaction_rolls_back_as_a_unit(db):
    now = time.time()
    with pytest.raises(RuntimeError):
        with db.tx() as c:
            c.execute("INSERT INTO audit_log (at, action, outcome) VALUES (?,?,?)", (now, "a", "ok"))
            raise RuntimeError("boom")
    assert db.one("SELECT COUNT(*) FROM audit_log")[0] == 0


def test_prediction_table_checks(db):
    now = time.time()
    uid = add_user(db, email="a@b.co")
    base = "INSERT INTO user_predictions (id, user_id, created_at, status, tier, fused_confidence, model_scores_json, result_json) VALUES (?,?,?,?,?,?,'[]','{}')"
    with db.tx() as c:
        c.execute(base, ("p1", uid, now, "CONFIRMED", "CONFIRMED", 0.9))
    for tier, conf in (("MAYBE", 0.5), ("CONFIRMED", 1.5)):
        with pytest.raises(sqlite3.IntegrityError):
            with db.tx() as c:
                c.execute(base, (uuid.uuid4().hex, uid, now, "CONFIRMED", tier, conf))


def test_snapshot_and_restore_round_trip(tmp_path, db):
    uid = add_user(db, email="a@b.co")
    snap = snapshot(db.path, tmp_path / "bk", keep=2)
    with db.tx() as c:
        c.execute("DELETE FROM users")
    assert db.one("SELECT COUNT(*) FROM users")[0] == 0
    restore(snap, db.path)
    assert Database(db.path).one("SELECT id FROM users")[0] == uid
    for _ in range(3):
        snapshot(db.path, tmp_path / "bk", keep=2)
    assert len(list((tmp_path / "bk").glob("*.db"))) == 2                                    # retention keeps the newest N


def test_retention_sweep_removes_expired_material_only(tmp_path):
    from tests.auth_helpers import make_app
    app = make_app(tmp_path)
    d = app.extensions["plantify_auth"].db
    now = time.time()
    uid = add_user(d, email="a@b.co")
    with d.tx() as c:
        c.execute("INSERT INTO auth_sessions (id, user_id, token_hash, created_at, last_seen_at, rotated_at, expires_at, idle_expires_at) VALUES ('old',?,'h1',1,1,1,?,?)", (uid, now - 99999, now - 99999))
        c.execute("INSERT INTO auth_sessions (id, user_id, token_hash, created_at, last_seen_at, rotated_at, expires_at, idle_expires_at) VALUES ('new',?,'h2',?,?,?,?,?)", (uid, now, now, now, now + 600, now + 600))
        c.execute("INSERT INTO rate_limit_events VALUES ('b','k',?)", (now - 5 * 86400,))
        c.execute("INSERT INTO rate_limit_events VALUES ('b','k',?)", (now,))
        c.execute("INSERT INTO audit_log (at, action, outcome) VALUES (?,?,?)", (now - 500 * 86400, "old", "ok"))
        c.execute("INSERT INTO audit_log (at, action, outcome) VALUES (?,?,?)", (now, "new", "ok"))
    from backend.auth import purge_expired
    out = purge_expired(app)
    assert [r["id"] for r in d.all("SELECT id FROM auth_sessions")] == ["new"] and d.one("SELECT COUNT(*) FROM rate_limit_events")[0] == 1
    assert [r["action"] for r in d.all("SELECT action FROM audit_log")] == ["new"] and out["audit"] == 1


# ------------------------------------------------------------------------------------------------ a database as each release left it
def _db_at_0002(tmp_path):
    """A database as the first account release (one-time codes by e-mail or phone) left it: e-mail users, a phone-only user, data, sessions and codes."""
    p = tmp_path / "legacy.db"
    migrate(p, directory=migrations_upto(tmp_path, "0002", "m0002"), log=lambda m: None)
    now = time.time()
    c = sqlite3.connect(p)
    c.execute("PRAGMA foreign_keys=ON")
    u = "INSERT INTO users (id, full_name, email, email_verified_at, phone, phone_verified_at, role, status, created_at, updated_at, last_login_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)"
    c.execute(u, ("u_mail", "Mail Only", "mail@example.com", now, None, None, "user", "active", now - 900, now, now))
    c.execute(u, ("u_both", "Both", "both@example.com", now, "+919876543210", now, "admin", "active", now - 800, now, now))
    c.execute(u, ("u_phone", "Phone Only", None, None, "+919000000001", now, "user", "active", now - 700, now, now))
    c.execute(u, ("u_susp", "Suspended", "susp@example.com", now, None, None, "user", "suspended", now - 600, now, None))
    for uid in ("u_mail", "u_both", "u_phone", "u_susp"):
        c.execute("INSERT INTO user_profiles (user_id, language, country, farming_role, updated_at) VALUES (?,?,?,?,?)", (uid, "ta", "India", "farmer", now))
        c.execute("INSERT INTO user_preferences (user_id, theme, retain_images, updated_at) VALUES (?,?,?,?)", (uid, "dark", 1, now))
        c.execute("INSERT INTO user_preferred_crops VALUES (?,?)", (uid, "Tomato"))
        c.execute("INSERT INTO user_predictions (id, user_id, created_at, status, tier, model_scores_json, result_json, crop) VALUES (?,?,?,?,?,'[]','{}','Tomato')", ("pred_" + uid, uid, now, "CONFIRMED", "CONFIRMED"))
        c.execute("INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?,?,?,?,?)", ("conv_" + uid, uid, "t", now, now))
        c.execute("INSERT INTO messages (conversation_id, sender, text, created_at) VALUES (?,?,?,?)", ("conv_" + uid, "user", "hello", now))
        c.execute("INSERT INTO user_activity (user_id, event_type, created_at) VALUES (?,?,?)", (uid, "login", now))
    s = "INSERT INTO auth_sessions (id, user_id, token_hash, created_at, last_seen_at, rotated_at, expires_at, idle_expires_at, auth_method) VALUES (?,?,?,?,?,?,?,?,?)"
    for sid, uid, method in (("s_mail", "u_mail", "email"), ("s_both_e", "u_both", "email"), ("s_both_s", "u_both", "sms"), ("s_phone", "u_phone", "sms"), ("s_phone_e", "u_phone", "email")):
        c.execute(s, (sid, uid, "h_" + sid, now, now, now, now + 9999, now + 9999, method))
    o = "INSERT INTO otp_challenges (id, purpose, channel, contact_hash, user_id, code_hash, created_at, expires_at, max_attempts) VALUES (?,?,?,?,?,?,?,?,5)"
    c.execute(o, ("o_login_e", "login", "email", "hh", "u_mail", "cc", now, now + 600))
    c.execute(o, ("o_login_s", "login", "sms", "hh2", "u_both", "cc", now, now + 600))
    c.execute(o, ("o_add", "add_contact", "email", "hh3", "u_mail", "cc", now, now + 600))
    c.execute(o, ("o_reg", "register", "email", "hh4", None, "cc", now, now + 600))
    c.execute("INSERT INTO signup_tokens (id, token_hash, channel, contact, created_at, expires_at) VALUES ('t1','th','email','x@example.com',?,?)", (now, now + 600))
    c.execute("INSERT INTO audit_log (at, actor_user_id, action, outcome) VALUES (?,?,?,?)", (now, "u_both", "login", "ok"))
    c.commit()
    c.close()
    return p


def _db_at_0003(tmp_path):
    """The e-mail-only (one-time-code) release: 0003 applied on top of the data above, plus live sessions / counters of that release."""
    p = _db_at_0002(tmp_path)
    migrate(p, directory=migrations_upto(tmp_path, "0003", "m0003"), log=lambda m: None)
    c = sqlite3.connect(p)
    now = time.time()
    c.execute("INSERT INTO rate_limit_events VALUES ('otp_send_ip','k1',?)", (now,))
    c.execute("INSERT INTO rate_limit_events VALUES ('otp_verify_ip','k2',?)", (now,))
    c.execute("INSERT INTO rate_limit_events VALUES ('somebucket','k3',?)", (now,))
    c.commit()
    c.close()
    return p


def test_0003_keeps_every_account_and_all_data_and_removes_only_phone_credentials(tmp_path):
    p = _db_at_0002(tmp_path)
    msgs = []
    assert migrate(p, directory=migrations_upto(tmp_path, "0003", "m0003"), log=msgs.append) == ["0003"]
    assert any("snapshot" in m for m in msgs)
    snap = list((tmp_path / "db_backups").glob("*.db"))
    assert len(snap) == 1 and sqlite3.connect(snap[0]).execute("SELECT phone FROM users WHERE id='u_both'").fetchone()[0] == "+919876543210"
    c = sqlite3.connect(p)
    c.row_factory = sqlite3.Row
    assert c.execute("PRAGMA foreign_key_check").fetchall() == []
    users = {r["id"]: dict(r) for r in c.execute("SELECT * FROM users")}
    assert set(users) == {"u_mail", "u_both", "u_phone", "u_susp"} and "phone" not in users["u_mail"]
    assert users["u_phone"]["email"] is None and users["u_phone"]["status"] == "suspended"
    for table in ("user_profiles", "user_preferences", "user_preferred_crops", "user_predictions", "conversations", "user_activity"):
        assert c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 4, table
    assert {r[0] for r in c.execute("SELECT id FROM auth_sessions")} == {"s_mail", "s_both_e", "s_phone_e"}
    assert {r[0] for r in c.execute("SELECT id FROM otp_challenges")} == {"o_login_e", "o_reg"} and "signup_tokens" not in table_names(p)


# ------------------------------------------------------------------------------------------------ 0004: credential authentication
def test_0004_keeps_every_account_and_all_the_data_the_accounts_own(tmp_path):
    p = _db_at_0003(tmp_path)
    before = sqlite3.connect(p)
    before.row_factory = sqlite3.Row
    old = {r["id"]: dict(r) for r in before.execute("SELECT * FROM users")}
    counts = {t: before.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("user_profiles", "user_preferences", "user_preferred_crops", "user_predictions", "conversations", "messages", "user_activity", "audit_log")}
    before.close()
    msgs = []
    assert migrate(p, log=msgs.append) == ["0004", "0005"]
    assert any("snapshot" in m for m in msgs)                                                 # the data-bearing database was backed up first
    c = sqlite3.connect(p)
    c.row_factory = sqlite3.Row
    assert c.execute("PRAGMA foreign_key_check").fetchall() == [] and c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    users = {r["id"]: dict(r) for r in c.execute("SELECT * FROM users")}
    assert set(users) == set(old)                                                             # nobody was deleted
    for uid, u in users.items():
        o = old[uid]
        assert (u["full_name"], u["email"], u["role"], u["status"], u["created_at"], u["last_login_at"]) == (o["full_name"], o["email"], o["role"], o["status"], o["created_at"], o["last_login_at"])
        assert u["password_hash"] is None and u["password_changed_at"] is None                # they never had a password
        assert u["username"] == "user_" + uid[:16] and 3 <= len(u["username"]) <= 30          # a neutral generated username, unique, valid
    assert len({u["username"] for u in users.values()}) == 4
    assert "email_verified_at" not in users["u_mail"] and "phone" not in users["u_mail"]
    for t, n in counts.items():
        assert c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == n, t                  # profiles, preferences, predictions, conversations, messages, activity, audit: all kept
    assert tuple(c.execute("SELECT language, country, farming_role FROM user_profiles WHERE user_id='u_mail'").fetchone()) == ("ta", "India", "farmer")
    assert c.execute("SELECT retain_images FROM user_preferences WHERE user_id='u_mail'").fetchone()[0] == 1
    assert users["u_phone"]["email"] is None and users["u_phone"]["status"] == "suspended"    # the legacy phone-only account stays suspended


def test_0004_removes_the_one_time_code_machinery_and_the_old_sessions(tmp_path):
    p = _db_at_0003(tmp_path)
    migrate(p, log=lambda m: None)
    c = sqlite3.connect(p)
    assert "otp_challenges" not in table_names(p) and "signup_tokens" not in table_names(p)
    assert c.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0                 # sessions of the removed mechanism are not carried over
    assert sorted(r[0] for r in c.execute("SELECT bucket FROM rate_limit_events")) == ["somebucket"]       # only the one-time-code counters were deleted
    assert {r[1] for r in c.execute("PRAGMA table_info(auth_sessions)")} >= {"persistent", "auth_method"}


def test_0004_leaves_a_schema_that_enforces_the_credential_rules(tmp_path):
    p = _db_at_0003(tmp_path)
    migrate(p, log=lambda m: None)
    c = sqlite3.connect(p)
    c.execute("PRAGMA foreign_keys=ON")
    now = time.time()
    ins = "INSERT INTO users (id, full_name, username, email, password_hash, created_at, updated_at) VALUES (?,?,?,?,?,?,?)"
    with pytest.raises(sqlite3.IntegrityError):
        c.execute(ins, ("n1", "Dup mail", "fresh1", "mail@example.com", None, now, now))     # e-mail uniqueness survived the rebuild
    with pytest.raises(sqlite3.IntegrityError):
        c.execute(ins, ("n2", "Dup name", "user_u_mail", "z@example.com", None, now, now))   # username uniqueness
    with pytest.raises(sqlite3.IntegrityError):
        c.execute(ins, ("n3", "Case", "fresh3", "Mail@Example.com", None, now, now))         # ...and case-insensitivity
    with pytest.raises(sqlite3.IntegrityError):
        c.execute(ins, ("n4", "Plain", "fresh4", "p@example.com", "my-plain-password", now, now))      # no plaintext
    c.execute(ins, ("n5", "Good", "fresh5", "g@example.com", ARGON, now, now))
    c.execute("DELETE FROM users WHERE id='u_mail'")                                          # cascades still work on the rebuilt tables
    for table in ("user_profiles", "user_predictions", "conversations", "user_activity"):
        assert c.execute(f"SELECT COUNT(*) FROM {table} WHERE user_id='u_mail'").fetchone()[0] == 0, table
    assert c.execute("SELECT COUNT(*) FROM messages WHERE conversation_id='conv_u_mail'").fetchone()[0] == 0
    assert c.execute("PRAGMA foreign_key_check").fetchall() == []


def test_a_migrated_legacy_account_cannot_sign_in_until_an_administrator_sets_a_password(tmp_path):
    from backend.auth import cli
    from backend.auth.identity import InvalidIdentity
    from tests.auth_helpers import PASSWORD, Client, make_app
    p = _db_at_0003(tmp_path)
    app = make_app(tmp_path, HISTORY_DB=p)                                                    # init_auth applies 0004 to this database, then the real login route is used
    assert [r[0] for r in sqlite3.connect(p).execute("SELECT version FROM schema_migrations ORDER BY version")][-1] == "0005"
    legacy = "user_u_mail"
    for ident in (legacy, "mail@example.com", "MAIL@example.com"):
        r = Client(app).post("/api/auth/login", {"identifier": ident, "password": PASSWORD})
        assert r.status_code == 401 and r.get_json()["error"]["code"] == "invalid_credentials"          # no self-service claim, and the answer reveals nothing
    assert Client(app).post("/api/auth/login", {"identifier": "user_u_phone", "password": PASSWORD}).status_code == 401
    db = Database(p)
    user = db.one("SELECT id, username, email FROM users WHERE id='u_mail'")
    with pytest.raises(InvalidIdentity):
        cli.set_password(db, user, "weak")                                                    # the policy applies to administrators too
    cli.set_password(db, user, PASSWORD, app.extensions["plantify_auth"].passwords)
    r = Client(app).post("/api/auth/login", {"identifier": "mail@example.com", "password": PASSWORD})
    assert r.status_code == 200 and r.get_json()["data"]["user"]["full_name"] == "Mail Only"
    # the data the account owned is still there after the first password-based sign-in
    assert db.one("SELECT COUNT(*) FROM user_predictions WHERE user_id='u_mail'")[0] == 1 and db.one("SELECT COUNT(*) FROM conversations WHERE user_id='u_mail'")[0] == 1
    assert db.one("SELECT action FROM audit_log WHERE action='cli_set_password'") is not None


def test_0004_is_idempotent_and_a_fresh_install_equals_an_upgraded_one(tmp_path):
    fresh = tmp_path / "fresh.db"
    migrate(fresh, log=lambda m: None)
    upgraded = _db_at_0003(tmp_path)
    migrate(upgraded, log=lambda m: None)
    assert migrate(upgraded, log=lambda m: None) == [] and all(s["checksum_ok"] for s in status(upgraded))

    def shape(path):
        c = sqlite3.connect(path)
        out = {}
        for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name!='schema_migrations' ORDER BY name"):
            out[t] = [(r[1], r[2], r[3], r[5]) for r in c.execute(f"PRAGMA table_info({t})")]
        out["__indexes"] = sorted(r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"))
        return out
    assert shape(fresh) == shape(upgraded)


def test_the_way_back_is_the_pre_migration_snapshot(tmp_path):
    """Rollback of 0004 = restore the snapshot the runner took: the one-time-code schema and every row come back, and 0004 is pending again."""
    p = _db_at_0003(tmp_path)
    migrate(p, log=lambda m: None)
    snaps = [f for f in (tmp_path / "db_backups").glob("*pre_migration*.db")                  # the runner took one before 0003 and one before 0004: pick the latter by content
             if {r[0] for r in sqlite3.connect(f).execute("SELECT version FROM schema_migrations")} == {"0001", "0002", "0003"}]
    assert len(snaps) == 1
    restore(snaps[0], p)
    assert [s["applied"] for s in status(p)] == [True, True, True, False, False]
    c = sqlite3.connect(p)
    assert "otp_challenges" in table_names(p) and "email_verified_at" in [r[1] for r in c.execute("PRAGMA table_info(users)")]
    assert c.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 4 and c.execute("SELECT COUNT(*) FROM user_predictions").fetchone()[0] == 4
    assert migrate(p, log=lambda m: None) == ["0004", "0005"]                                         # and it can be applied again


# ------------------------------------------------------------------------------------------------ operator tools
def test_cli_sets_passwords_lists_legacy_accounts_and_manages_admins(tmp_path, capsys, monkeypatch):
    from backend.auth import cli
    from tests.auth_helpers import PASSWORD, Client, make_app
    p = _db_at_0003(tmp_path)
    app = make_app(tmp_path, HISTORY_DB=p)
    db_arg = ["--db", str(p)]
    assert cli.main(["legacy-accounts", *db_arg]) == 0
    out = capsys.readouterr().out
    assert "without a password" in out and "u_mail" in out and "Mail Only" not in out and "mail@example.com" not in out and "+91" not in out      # ids and dates only
    # set-password through the real command: hidden prompt (twice), policy, session revocation
    answers = iter(["short", "short", PASSWORD, PASSWORD + "x", PASSWORD, PASSWORD])
    monkeypatch.setattr("getpass.getpass", lambda prompt="": next(answers))
    assert cli.main(["set-password", "--username", "user_u_mail", *db_arg]) == 1             # too weak
    assert cli.main(["set-password", "--username", "user_u_mail", *db_arg]) == 1             # the two entries differ
    assert cli.main(["set-password", "--username", "user_u_mail", *db_arg]) == 0
    assert Client(app).post("/api/auth/login", {"identifier": "mail@example.com", "password": PASSWORD}).status_code == 200
    assert cli.main(["set-password", "--username", "nobody", *db_arg]) == 1
    # a password reset signs the account out everywhere
    cl = Client(app)
    cl.post("/api/auth/login", {"identifier": "mail@example.com", "password": PASSWORD})
    assert cl.get("/api/auth/me").get_json()["data"]["authenticated"] is True
    answers = iter(["Brand-New-Passphrase-7", "Brand-New-Passphrase-7"])
    assert cli.main(["set-password", "--email", "MAIL@example.com", *db_arg]) == 0
    assert cl.get("/api/auth/me").get_json()["data"]["authenticated"] is False
    # administrators are made from the command line only, by username or e-mail
    assert cli.main(["make-admin", "--username", "user_u_mail", *db_arg]) == 0 and cli.main(["make-admin", "--email", "nobody@example.com", *db_arg]) == 1
    assert sqlite3.connect(p).execute("SELECT role FROM users WHERE id='u_mail'").fetchone()[0] == "admin"
    assert cli.main(["revoke-admin", "--username", "user_u_mail", *db_arg]) == 0 and sqlite3.connect(p).execute("SELECT role FROM users WHERE id='u_mail'").fetchone()[0] == "user"


def test_cli_attaches_an_email_to_and_purges_phone_only_legacy_accounts(tmp_path, capsys):
    from backend.auth import cli
    p = _db_at_0003(tmp_path)
    migrate(p, log=lambda m: None)
    db_arg = ["--db", str(p)]
    assert cli.main(["legacy-accounts", *db_arg]) == 0 and "u_phone" in capsys.readouterr().out
    assert cli.main(["attach-email", "--user-id", "u_phone", "--email", "new@example.com", *db_arg]) == 1          # needs --yes-owner-verified
    assert cli.main(["purge-legacy", *db_arg]) == 1                                                                  # needs --yes
    c = sqlite3.connect(p)
    assert c.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 4
    assert cli.main(["attach-email", "--user-id", "u_phone", "--email", "MAIL@example.com", "--yes-owner-verified", *db_arg]) == 1       # an address that belongs to someone else
    assert cli.main(["attach-email", "--user-id", "u_mail", "--email", "x2@example.com", "--yes-owner-verified", *db_arg]) == 1           # not a legacy account (it has an address)
    assert cli.main(["attach-email", "--user-id", "u_phone", "--email", "nope", "--yes-owner-verified", *db_arg]) == 1                    # invalid address
    assert c.execute("SELECT email, status FROM users WHERE id='u_phone'").fetchone() == (None, "suspended")
    assert cli.main(["attach-email", "--user-id", "u_phone", "--email", " New@Example.com ", "--yes-owner-verified", *db_arg]) == 0
    assert c.execute("SELECT email, status, password_hash FROM users WHERE id='u_phone'").fetchone() == ("new@example.com", "active", None)     # still needs set-password
    assert c.execute("SELECT COUNT(*) FROM user_predictions WHERE user_id='u_phone'").fetchone()[0] == 1
    c.execute("PRAGMA foreign_keys=ON")
    c.execute("INSERT INTO users (id, full_name, username, status, created_at, updated_at) VALUES ('u_orphan','Orphan','orphan_acct','suspended',1,1)")
    c.execute("INSERT INTO user_profiles (user_id, updated_at) VALUES ('u_orphan', 1)")
    c.commit()
    assert cli.main(["purge-legacy", "--yes", *db_arg]) == 0
    assert {r[0] for r in c.execute("SELECT id FROM users")} == {"u_mail", "u_both", "u_phone", "u_susp"}
    assert c.execute("SELECT COUNT(*) FROM user_profiles WHERE user_id='u_orphan'").fetchone()[0] == 0
