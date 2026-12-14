"""Profile, username / e-mail changes, password change, data export and permanent account deletion (each credential-changing step re-checks the current password)."""

import json
import sqlite3

import pytest

from tests.auth_helpers import PASSWORD, Client, login, make_app, register
from tests.test_user_isolation import jpeg, result

EMAIL = "farmer@example.com"
OWNED = ("user_profiles", "user_preferences", "user_preferred_crops", "auth_sessions", "user_predictions", "conversations", "user_activity")


@pytest.fixture()
def app(tmp_path):
    return make_app(tmp_path)


def db(app):
    return sqlite3.connect(app.config["HISTORY_DB"])


def test_profile_view_and_edit(app):
    cl = register(app, EMAIL, preferred_crops=["Tomato"], country="India", state="Tamil Nadu", district="Coimbatore", farming_role="farmer")
    p = cl.get("/api/account/profile").get_json()["data"]
    assert p["profile"]["district"] == "Coimbatore" and p["profile_completion"]["percent"] == 88 and p["profile_completion"]["missing"] == ["Profile photo"]
    r = cl.patch("/api/account/profile", {"full_name": "Asha K.", "state": "Kerala", "preferred_crops": ["Potato", "Corn (maize)"], "farming_role": "researcher"})
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["full_name"] == "Asha K." and d["profile"]["state"] == "Kerala" and d["profile"]["preferred_crops"] == ["Corn (maize)", "Potato"]
    for bad in ({"full_name": ""}, {"full_name": "x" * 101}, {"farming_role": "wizard"}, {"preferred_crops": "tomato"}, {"language": "klingon"}, {"state": "a" * 81}, {"district": "<script>"}):
        assert cl.patch("/api/account/profile", bad).status_code == 400, bad
    assert cl.patch("/api/account/profile", {"state": None, "farming_role": ""}).status_code == 200      # optional fields can be cleared
    assert cl.get("/api/account/profile").get_json()["data"]["profile"]["farming_role"] is None
    assert "profile_update" in [x["event"] for x in cl.get("/api/me/activity").get_json()["data"]["items"]]


def test_the_profile_asks_only_for_what_plantify_needs(app):
    cl = register(app, EMAIL)
    keys = set(cl.get("/api/account/profile").get_json()["data"]["profile"])
    assert keys == {"language", "country", "state", "district", "farming_role", "farming_role_label", "preferred_crops", "has_photo"}      # no age, gender, address, ID ...


def test_preferences_including_the_image_retention_opt_in(app):
    cl = register(app, EMAIL)
    pr = cl.get("/api/account/preferences").get_json()["data"]
    assert pr == {"theme": "system", "notifications": False, "retain_images": False, "language": "en"}      # privacy-preserving defaults
    r = cl.patch("/api/account/preferences", {"theme": "dark", "notifications": True, "retain_images": True, "language": "hi"})
    assert r.get_json()["data"] == {"theme": "dark", "notifications": True, "retain_images": True, "language": "hi"}
    assert cl.get("/api/account/profile").get_json()["data"]["profile"]["language"] == "hi"             # one source of truth for the language
    for bad in ({"theme": "neon"}, {"retain_images": "yes"}, {"notifications": 1}, {"language": "zz"}):
        assert cl.patch("/api/account/preferences", bad).status_code == 400


NEW_PASSWORD = "Second-Secret-Pass-42"


def test_the_profile_shows_the_documented_fields_and_never_a_credential(app):
    cl = register(app, EMAIL, language="ta", farming_role="farmer", preferred_crops=["Tomato"])
    u = cl.get("/api/account/profile").get_json()["data"]
    assert u["full_name"] == "Asha Kumar" and u["username"] == "farmer" and u["email"] == EMAIL and u["created_at"] > 0
    assert u["profile"]["language"] == "ta" and u["profile"]["farming_role"] == "farmer" and u["profile"]["preferred_crops"] == ["Tomato"] and u["profile"]["has_photo"] is False
    assert "password_hash" not in json.dumps(u) and "argon2" not in json.dumps(u) and "phone" not in u and "email_verified" not in u


def test_the_profile_endpoint_cannot_change_credentials_or_privileges(app):
    cl = register(app, EMAIL)
    r = cl.patch("/api/account/profile", {"username": "hacker", "email": "attacker@example.com", "password_hash": "$argon2id$x", "role": "admin", "status": "suspended", "full_name": "Asha K"})
    assert r.status_code == 200 and r.get_json()["data"]["full_name"] == "Asha K"
    assert db(app).execute("SELECT username, email, role, status FROM users").fetchall() == [("farmer", EMAIL, "user", "active")]


# ------------------------------------------------------------------------------------------------ username and email
def test_changing_the_username_and_email_needs_the_current_password_and_stays_unique(app):
    cl = register(app, EMAIL)
    register(app, "bob@example.com", name="Bob")
    body = {"username": "Asha.K", "email": "New.Address@Example.com"}
    r = cl.patch("/api/account/identity", {**body, "current_password": "wrong-password-1"})
    assert r.status_code == 403 and r.get_json()["error"]["code"] == "wrong_password"
    assert cl.patch("/api/account/identity", body).status_code == 403                                                 # no password at all
    assert db(app).execute("SELECT username, email FROM users WHERE email=?", (EMAIL,)).fetchone() == ("farmer", EMAIL)
    r = cl.patch("/api/account/identity", {**body, "current_password": PASSWORD})
    assert r.status_code == 200 and (r.get_json()["data"]["username"], r.get_json()["data"]["email"]) == ("asha.k", "new.address@example.com")
    login(app, "asha.k")                                                                                              # the new username signs in
    login(app, "new.address@example.com")                                                                             # ...and so does the new e-mail address
    assert Client(app).post("/api/auth/login", {"identifier": "farmer", "password": PASSWORD}).status_code == 401    # the old username is free again
    # uniqueness (case-insensitive) against another account
    assert cl.patch("/api/account/identity", {"username": "BOB", "current_password": PASSWORD}).get_json()["error"] == {"code": "username_taken", "message": "That username is already taken.", "details": {"field": "username"}}
    assert cl.patch("/api/account/identity", {"email": "Bob@example.com", "current_password": PASSWORD}).status_code == 409
    for bad in ({"username": "x"}, {"username": "admin"}, {"email": "nope"}, {}):
        assert cl.patch("/api/account/identity", {**bad, "current_password": PASSWORD}).status_code == 400, bad
    # re-saving the current values is accepted and changes nothing; an old username becomes available to others
    assert cl.patch("/api/account/identity", {"username": "asha.k", "current_password": PASSWORD}).status_code == 200
    assert register(app, "farmer", name="Newcomer").get("/api/auth/me").get_json()["data"]["user"]["username"] == "farmer"
    assert "identity_update" in [x["event"] for x in cl.get("/api/me/activity").get_json()["data"]["items"]]


def test_wrong_current_passwords_are_throttled_per_account(app):
    cl = register(app, EMAIL)
    codes = [cl.patch("/api/account/identity", {"username": "other", "current_password": f"wrong-password-{i}"}).status_code for i in range(7)]
    assert codes == [403] * 5 + [429] * 2
    assert cl.patch("/api/account/identity", {"username": "other", "current_password": PASSWORD}).status_code == 429          # even the right one is refused while throttled
    assert cl.post("/api/account/password", {"current_password": PASSWORD, "new_password": NEW_PASSWORD, "confirm_password": NEW_PASSWORD}).status_code == 429


# ------------------------------------------------------------------------------------------------ password change
def test_password_change_needs_the_current_password_and_a_strong_matching_new_one(app):
    cl = register(app, EMAIL)
    ok_body = {"current_password": PASSWORD, "new_password": NEW_PASSWORD, "confirm_password": NEW_PASSWORD}
    assert cl.post("/api/account/password", {**ok_body, "current_password": "wrong-password-1"}).get_json()["error"]["code"] == "wrong_password"
    assert cl.post("/api/account/password", {**ok_body, "confirm_password": NEW_PASSWORD + "x"}).get_json()["error"]["code"] == "password_mismatch"
    for weak in ("short", "password123", "farmer-farmer", PASSWORD):
        r = cl.post("/api/account/password", {"current_password": PASSWORD, "new_password": weak, "confirm_password": weak})
        assert r.status_code == 400 and r.get_json()["error"]["code"] == "weak_password", weak
    assert cl.post("/api/account/password", {"new_password": NEW_PASSWORD, "confirm_password": NEW_PASSWORD}).status_code == 403   # no current password
    assert Client(app).post("/api/auth/login", {"identifier": "farmer", "password": PASSWORD}).status_code == 200                # nothing changed so far
    r = cl.post("/api/account/password", ok_body)
    assert r.status_code == 200 and r.get_json()["data"]["changed"] is True
    assert NEW_PASSWORD not in r.get_data(as_text=True) and PASSWORD not in r.get_data(as_text=True)
    assert Client(app).post("/api/auth/login", {"identifier": "farmer", "password": PASSWORD}).status_code == 401                # the old password is dead
    assert Client(app).post("/api/auth/login", {"identifier": "farmer", "password": NEW_PASSWORD}).status_code == 200
    stored = db(app).execute("SELECT password_hash, password_changed_at FROM users").fetchone()
    assert stored[0].startswith("$argon2id$") and NEW_PASSWORD not in "\n".join(db(app).iterdump()) and stored[1] is not None
    assert "password_change" in [x["event"] for x in cl.get("/api/me/activity").get_json()["data"]["items"]]


def test_changing_the_password_signs_every_other_device_out_but_not_this_one(app):
    here = register(app, EMAIL)
    phone, laptop = login(app, EMAIL), login(app, EMAIL)
    stolen = laptop.cookie()
    old_cookie = here.cookie()
    r = here.post("/api/account/password", {"current_password": PASSWORD, "new_password": NEW_PASSWORD, "confirm_password": NEW_PASSWORD})
    assert r.get_json()["data"]["other_sessions_signed_out"] == 2
    assert here.get("/api/auth/me").get_json()["data"]["authenticated"] is True                                   # this device stays signed in
    assert phone.get("/api/auth/me").get_json()["data"]["authenticated"] is False and laptop.get("/api/auth/me").get_json()["data"]["authenticated"] is False
    replay = app.test_client()
    replay.set_cookie("plantify_session", stolen, domain="localhost")
    assert replay.get("/api/me/dashboard").status_code == 401                                                     # a copied cookie is worthless now
    assert here.cookie() != old_cookie                                                                            # the surviving session got a fresh cookie value
    assert db(app).execute("SELECT COUNT(*) FROM auth_sessions WHERE revoked_at IS NULL").fetchone()[0] == 1


# ------------------------------------------------------------------------------------------------ deletion
def test_account_deletion_needs_the_password_and_the_word_delete_and_removes_everything(app):
    cl = register(app, EMAIL, preferred_crops=["Tomato"])
    other = register(app, "bob@example.com", name="Bob")
    uid = cl.get("/api/auth/me").get_json()["data"]["user"]["id"]
    bob = other.get("/api/auth/me").get_json()["data"]["user"]["id"]
    ad = app.extensions["plantify_auth"]
    from PIL import Image
    ad.data.save_prediction(uid, result(), 100.0, "a.jpg", image=Image.open(jpeg()))
    ad.data.save_prediction(bob, result(), 100.0, "b.jpg")
    c = cl.post("/api/me/conversations", {"title": "mine"}).get_json()["data"]["id"]
    cl.req("PUT", "/api/account/photo", data={"photo": (jpeg(), "p.jpg")}, content_type="multipart/form-data")
    assert list(ad.files_dir.glob("images/*.jpg")) and list(ad.files_dir.glob("avatars/*.jpg"))

    assert cl.post("/api/account/delete", {"password": PASSWORD, "confirm": "yes"}).get_json()["error"]["code"] == "confirmation_required"
    assert cl.post("/api/account/delete", {"confirm": "DELETE"}).get_json()["error"]["code"] == "wrong_password"
    assert cl.post("/api/account/delete", {"password": "wrong-password-1", "confirm": "DELETE"}).status_code == 403
    assert db(app).execute("SELECT COUNT(*) FROM users").fetchone()[0] == 2                              # nothing happened yet
    done = cl.post("/api/account/delete", {"password": PASSWORD, "confirm": "DELETE"})
    assert done.status_code == 200 and done.get_json()["data"]["deleted"] is True

    conn = db(app)
    assert conn.execute("SELECT COUNT(*) FROM users WHERE id=?", (uid,)).fetchone()[0] == 0
    for t in OWNED:
        assert conn.execute(f"SELECT COUNT(*) FROM {t} WHERE user_id=?", (uid,)).fetchone()[0] == 0, t
    assert conn.execute("SELECT COUNT(*) FROM messages WHERE conversation_id=?", (c,)).fetchone()[0] == 0
    assert not list(ad.files_dir.glob("avatars/*.jpg")) and len(list(ad.files_dir.glob("images/*.jpg"))) == 0
    assert cl.get("/api/auth/me").get_json()["data"]["authenticated"] is False                            # the session died with the account
    assert cl.get("/api/me/dashboard").status_code == 401
    assert Client(app).post("/api/auth/login", {"identifier": "farmer", "password": PASSWORD}).status_code == 401   # the credentials are gone
    # the other user is untouched, the audit trail keeps a record that holds no address, name or password
    assert other.get("/api/me/dashboard").get_json()["data"]["total_analyses"] == 1
    rows = conn.execute("SELECT action, details_json FROM audit_log WHERE action='account_deleted'").fetchall()
    assert len(rows) == 1 and EMAIL not in rows[0][1] and "farmer" not in rows[0][1]
    fresh = register(app, EMAIL, name="Again")                                                            # the username and address are free again, as a brand-new empty account
    assert fresh.get("/api/me/dashboard").get_json()["data"]["total_analyses"] == 0


def test_one_user_cannot_delete_another_account_and_wrong_passwords_are_throttled(app):
    a = register(app, EMAIL)
    b = register(app, "bob@example.com", name="Bob")
    assert b.post("/api/account/delete", {"password": PASSWORD, "confirm": "DELETE", "user_id": "x", "username": "farmer"}).status_code == 200   # deletes ONLY the caller (Bob), whatever the body says
    assert db(app).execute("SELECT username FROM users").fetchall() == [("farmer",)]
    codes = [a.post("/api/account/delete", {"password": f"wrong-password-{i}", "confirm": "DELETE"}).status_code for i in range(6)]
    assert codes == [403] * 5 + [429]
    assert db(app).execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1                                 # throttled: even the right password is refused for now


def test_export_contains_only_own_data(app):
    a, b = register(app, EMAIL, name="Alice"), register(app, "bob@example.com", name="Bob")
    ua = a.get("/api/auth/me").get_json()["data"]["user"]["id"]
    app.extensions["plantify_auth"].data.save_prediction(ua, result(), 100.0)
    a.post("/api/me/conversations", {"title": "Alice only"})
    r = a.get("/api/account/export")
    assert r.status_code == 200 and "attachment" in r.headers["Content-Disposition"]
    data = json.loads(r.get_data(as_text=True))
    assert data["account"]["full_name"] == "Alice" and len(data["predictions"]) == 1 and data["conversations"][0]["title"] == "Alice only"
    assert "bob@example.com" not in r.get_data(as_text=True) and "Bob" not in r.get_data(as_text=True)


def test_assistant_conversation_lifecycle(app):
    class FakeBot:
        def answer(self, q, context_label=None):
            return {"question": q, "answer": f"Answer about {context_label or 'general'}", "grounded": True, "answer_type": "knowledge_base",
                    "sources": [{"title": "Late blight", "section": "Symptoms", "document": "kb/tomato_late_blight.md", "rank": 1}], "notes": [], "follow_ups": [], "understanding": {"intent": "symptoms"}}
    app.extensions["plantify"] = {"chatbot": FakeBot()}
    cl = register(app, EMAIL)
    cid = cl.post("/api/me/conversations", {"context_label": "Tomato___Late_blight"}).get_json()["data"]["id"]
    r = cl.post(f"/api/me/conversations/{cid}/messages", {"question": "What are the symptoms of late blight?"})
    assert r.status_code == 200 and r.get_json()["data"]["reply"]["grounded"] is True
    conv = cl.get(f"/api/me/conversations/{cid}").get_json()["data"]
    assert [m["sender"] for m in conv["messages"]] == ["user", "assistant"] and conv["title"].startswith("What are the symptoms")
    assert conv["messages"][1]["sources"] == [{"title": "Late blight", "section": "Symptoms", "document": "kb/tomato_late_blight.md", "rank": 1}]   # exactly the retrieved sources
    assert "Tomato___Late_blight" in conv["messages"][1]["text"]                                         # the stored context was used
    assert cl.post(f"/api/me/conversations/{cid}/messages", {"question": ""}).status_code == 400
    assert cl.post(f"/api/me/conversations/{cid}/messages", {"question": "x" * 501}).status_code == 400
    assert cl.patch(f"/api/me/conversations/{cid}", {"title": "Blight notes"}).get_json()["data"]["title"] == "Blight notes"
    assert cl.patch(f"/api/me/conversations/{cid}", {"title": " "}).status_code == 400
    assert [c["title"] for c in cl.get("/api/me/conversations?q=symptoms").get_json()["data"]["items"]] == ["Blight notes"]       # searches message text too
    assert cl.get("/api/me/conversations?q=zzzz").get_json()["data"]["items"] == []
    # an ungrounded reply stores no fabricated sources
    app.extensions["plantify"]["chatbot"].answer = lambda q, context_label=None: {"answer": "I could not find this.", "grounded": False, "sources": [], "answer_type": "fallback"}
    cl.post(f"/api/me/conversations/{cid}/messages", {"question": "Who won the cricket match?"})
    last = cl.get(f"/api/me/conversations/{cid}").get_json()["data"]["messages"][-1]
    assert last["grounded"] is False and last["sources"] == []
    assert cl.delete(f"/api/me/conversations/{cid}").status_code == 200 and cl.get(f"/api/me/conversations/{cid}").status_code == 404
    assert db(app).execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0


def test_accounts_and_sessions_persist_across_an_application_restart(tmp_path):
    """Database persistence: a second application instance on the same database file sees the account, its profile, its session and its history."""
    first = make_app(tmp_path)
    cl = register(first, EMAIL, name="Asha Kumar", language="ta", farming_role="farmer", preferred_crops=["Tomato"])
    uid = cl.get("/api/auth/me").get_json()["data"]["user"]["id"]
    first.extensions["plantify_auth"].data.save_prediction(uid, result(), 100.0)
    cookie = cl.cookie()

    second = make_app(tmp_path)                                                              # "restart": a brand-new app object, the same database file
    assert second is not first
    again = Client(second)
    again.c.set_cookie("plantify_session", cookie, domain="localhost")                       # the browser still holds the session cookie
    me = again.refresh_csrf()
    assert me["authenticated"] is True and me["user"]["id"] == uid and me["user"]["email"] == EMAIL and me["user"]["username"] == "farmer"
    assert me["user"]["profile"]["language"] == "ta" and me["user"]["profile"]["preferred_crops"] == ["Tomato"] and me["user"]["full_name"] == "Asha Kumar"
    assert again.get("/api/me/predictions").get_json()["data"]["total"] == 1
    fresh = login(second, EMAIL)                                                              # and the password still signs the same account in
    assert fresh.get("/api/auth/me").get_json()["data"]["user"]["id"] == uid
    assert db(second).execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1


def test_profile_edits_are_saved_to_the_database_and_survive_a_restart(tmp_path):
    first = make_app(tmp_path)
    cl = register(first, EMAIL)
    assert cl.patch("/api/account/profile", {"full_name": "Asha K.", "language": "hi", "farming_role": "researcher", "preferred_crops": ["Potato"]}).status_code == 200
    second = make_app(tmp_path)
    p = login(second, EMAIL).get("/api/account/profile").get_json()["data"]
    assert p["full_name"] == "Asha K." and p["profile"]["language"] == "hi" and p["profile"]["farming_role"] == "researcher" and p["profile"]["preferred_crops"] == ["Potato"]
    assert p["email"] == EMAIL and p["username"] == "farmer" and p["created_at"] > 0
