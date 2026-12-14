"""User A must never see, change or delete User B's records; unauthenticated callers reach nothing private. Enforced and tested at the API (not just hidden in the UI)."""

import io
import sqlite3

import pytest
from PIL import Image

from tests.auth_helpers import Client, make_app, register


def result(crop="Tomato", disease="Late blight", tier="CONFIRMED", conf=0.97, label="Tomato___Late_blight"):
    return {"analysis_id": "a" * 32, "status": "CONFIRMED" if tier == "CONFIRMED" else "UNCERTAIN", "state": "OK", "primary_model": "vit_rw_v3", "latency_ms": 250.5,
            "tier": {"key": tier, "label": tier.title(), "kind": "ok", "headline": "h", "meaning": "m", "fused_confidence": conf, "confirmation_threshold": 0.9, "probable_threshold": 0.5},
            "candidate": {"raw_label": label, "crop": crop, "disease": disease, "is_healthy": False, "prediction_confidence": conf, "calibrated_confidence": conf, "confirmed": True},
            "models": [{"key": "vit_rw_v3", "label": "ViT-B/16", "predicted_label": label, "confidence": conf, "calibrated_confidence": conf, "agrees_with_decision": True,
                        "top3": [{"raw_label": label, "plant": crop, "disease": disease, "score": conf, "calibrated_score": conf}], "per_class_scores": {label: conf}},
                       {"key": "mobilenetv2_rw_v3", "label": "MobileNetV2", "predicted_label": label, "confidence": 0.9, "calibrated_confidence": 0.9, "agrees_with_decision": True, "top3": []}],
            "fusion": {"weights": {"a": 1}, "fused_confidence": conf, "threshold": 0.9, "individual_predictions": {}, "models_disagree": False},
            "verification": {"status": "CONFIRMED", "summary": "s", "reason_text": []}, "image_analysis": {"quality_failures": []}}


@pytest.fixture()
def world(tmp_path):
    app = make_app(tmp_path)
    a, b = register(app, "alice@example.com", name="Alice"), register(app, "bob@example.com", name="Bob")
    ids = lambda cl: cl.get("/api/auth/me").get_json()["data"]["user"]["id"]  # noqa: E731
    return app, a, b, ids(a), ids(b)


def jpeg(color=(10, 120, 30)):
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color).save(buf, "JPEG")
    buf.seek(0)
    return buf


def test_every_private_route_requires_a_session(tmp_path):
    app = make_app(tmp_path)
    anon = Client(app)
    checked = 0
    for rule in app.url_map.iter_rules():
        if not rule.rule.startswith(("/api/me/", "/api/account/", "/api/admin/")) and rule.rule not in ("/api/auth/logout-all", "/api/auth/sessions", "/api/auth/session/refresh"):
            continue
        path = rule.rule.replace("<pid>", "x").replace("<cid>", "x").replace("<uid>", "x").replace("<channel>", "email")
        for method in sorted(rule.methods - {"HEAD", "OPTIONS"}):
            r = anon.req(method, path)
            assert r.status_code == 401, (method, path, r.status_code)
            assert r.get_json()["error"]["code"] == "not_authenticated"
            checked += 1
    assert checked >= 30


def test_predictions_are_isolated(world):
    app, a, b, ua, ub = world
    pa = app.extensions["plantify_auth"].data.save_prediction(ua, result("Tomato", "Late blight"), 250.5)
    pb = app.extensions["plantify_auth"].data.save_prediction(ub, result("Potato", "Early blight", label="Potato___Early_blight"), 180.0)
    la, lb = a.get("/api/me/predictions").get_json()["data"], b.get("/api/me/predictions").get_json()["data"]
    assert [i["id"] for i in la["items"]] == [pa] and [i["id"] for i in lb["items"]] == [pb]
    assert a.get(f"/api/me/predictions/{pa}").status_code == 200
    for r in (b.get(f"/api/me/predictions/{pa}"), b.delete(f"/api/me/predictions/{pa}"), b.get(f"/api/me/predictions/{pa}/image")):
        assert r.status_code == 404                                                           # indistinguishable from a missing id
    assert a.get(f"/api/me/predictions/{pa}").status_code == 200                              # the failed delete changed nothing
    assert b.delete("/api/me/predictions").get_json()["data"]["deleted"] == 1                 # clearing is scoped to the caller
    assert a.get("/api/me/predictions").get_json()["data"]["total"] == 1


def test_dashboard_figures_are_this_users_own_records(world):
    app, a, b, ua, ub = world
    d = app.extensions["plantify_auth"].data
    for crop in ("Tomato", "Tomato", "Potato"):
        d.save_prediction(ua, result(crop, "x", label=f"{crop}___x"), 100.0)
    d.save_prediction(ub, result("Corn (maize)", "y", label="Corn_(maize)___y"), 300.0)
    da, db_ = a.get("/api/me/dashboard").get_json()["data"], b.get("/api/me/dashboard").get_json()["data"]
    assert da["total_analyses"] == 3 and db_["total_analyses"] == 1
    assert da["frequent_crops"] == [{"crop": "Tomato", "count": 2}, {"crop": "Potato", "count": 1}]
    assert db_["frequent_crops"] == [{"crop": "Corn (maize)", "count": 1}]
    assert da["average_processing_ms"] == 100.0 and db_["average_processing_ms"] == 300.0
    assert all(p["crop"] in ("Tomato", "Potato") for p in da["recent_predictions"])
    assert sum(x["count"] for x in da["daily_counts"]) == 3 and len(da["daily_counts"]) == 30


def test_conversations_are_isolated(world):
    app, a, b, ua, ub = world
    cid = a.post("/api/me/conversations", {"title": "Alice's tomato questions"}).get_json()["data"]["id"]
    assert b.get(f"/api/me/conversations/{cid}").status_code == 404
    assert b.patch(f"/api/me/conversations/{cid}", {"title": "hijacked"}).status_code == 404
    assert b.delete(f"/api/me/conversations/{cid}").status_code == 404
    assert b.post(f"/api/me/conversations/{cid}/messages", {"question": "hello"}).status_code == 404
    assert b.get("/api/me/conversations").get_json()["data"]["items"] == []
    assert b.get("/api/me/conversations?q=tomato").get_json()["data"]["items"] == []
    got = a.get(f"/api/me/conversations/{cid}").get_json()["data"]
    assert got["title"] == "Alice's tomato questions"


def test_activity_is_isolated_and_never_contains_secrets_or_contacts(world):
    app, a, b, ua, ub = world
    a.patch("/api/account/profile", {"full_name": "Alice A"})
    acts_a = a.get("/api/me/activity").get_json()["data"]["items"]
    acts_b = b.get("/api/me/activity").get_json()["data"]["items"]
    assert {"registration", "profile_update"} <= {x["event"] for x in acts_a}
    assert "profile_update" not in {x["event"] for x in acts_b}
    blob = str(acts_a) + str(acts_b)
    assert "alice@example.com" not in blob and "bob@example.com" not in blob
    raw = sqlite3.connect(app.config["HISTORY_DB"]).execute("SELECT group_concat(details_json) FROM user_activity").fetchone()[0]
    assert "@" not in (raw or "")


def test_profile_photo_is_private_and_reencoded(world):
    app, a, b, ua, ub = world
    big = io.BytesIO()
    img = Image.new("RGB", (800, 600), (200, 30, 30))
    exif = Image.Exif()
    exif[0x010F] = "SecretCameraMaker"
    img.save(big, "JPEG", exif=exif)
    big.seek(0)
    r = a.req("PUT", "/api/account/photo", data={"photo": (big, "me.jpg")}, content_type="multipart/form-data")
    assert r.status_code == 200
    mine = a.get("/api/account/photo")
    assert mine.status_code == 200 and mine.mimetype == "image/jpeg"
    data = mine.data
    mine.close()
    out = Image.open(io.BytesIO(data))
    assert out.size == (256, 256) and "SecretCameraMaker" not in str(out.getexif()) and b"SecretCameraMaker" not in data
    assert b.get("/api/account/photo").status_code == 404                                     # Bob has none; there is no way to name Alice's file
    for bad in ((io.BytesIO(b"not an image"), "x.jpg"), (io.BytesIO(b"GIF89a" + b"0" * 50), "x.gif")):
        assert a.req("PUT", "/api/account/photo", data={"photo": bad}, content_type="multipart/form-data").status_code == 400
    assert a.delete("/api/account/photo").status_code == 200 and a.get("/api/account/photo").status_code == 404


def test_retained_photographs_are_owner_only_and_removed_with_the_entry(world):
    app, a, b, ua, ub = world
    d = app.extensions["plantify_auth"].data
    pid = d.save_prediction(ua, result(), 100.0, "leaf.jpg", image=Image.open(jpeg()))
    row = a.get(f"/api/me/predictions/{pid}").get_json()["data"]
    assert row["image_retained"] is True
    with a.get(f"/api/me/predictions/{pid}/image") as img:                                      # (closing the response releases the file handle, which Windows would otherwise keep locked)
        assert img.status_code == 200 and img.mimetype == "image/jpeg"
    assert b.get(f"/api/me/predictions/{pid}/image").status_code == 404
    files = list(app.extensions["plantify_auth"].files_dir.glob("images/*.jpg"))
    assert len(files) == 1
    assert a.delete(f"/api/me/predictions/{pid}").status_code == 200
    assert not list(app.extensions["plantify_auth"].files_dir.glob("images/*.jpg"))


def test_no_photograph_is_stored_without_a_stored_preference_and_request(world):
    app, a, b, ua, ub = world
    users = app.extensions["plantify_auth"].users
    assert users.retains_images(ua) is False                                                  # opt-in: off by default
    pid = app.extensions["plantify_auth"].data.save_prediction(ua, result(), 100.0, "leaf.jpg", image=None)
    row = a.get(f"/api/me/predictions/{pid}").get_json()["data"]
    assert row["image_retained"] is False and a.get(f"/api/me/predictions/{pid}/image").status_code == 404


def test_history_search_filter_sort_and_pagination(world):
    app, a, b, ua, ub = world
    d = app.extensions["plantify_auth"].data
    for i in range(12):
        crop = "Tomato" if i % 2 == 0 else "Potato"
        d.save_prediction(ua, result(crop, f"Disease {i}", tier="CONFIRMED" if i % 3 else "UNCERTAIN", conf=0.5 + i / 30, label=f"{crop}___d{i}"), 100 + i)
    g = lambda q: a.get("/api/me/predictions?" + q).get_json()["data"]  # noqa: E731
    assert g("per_page=5")["total"] == 12 and len(g("per_page=5")["items"]) == 5 and g("per_page=5")["pages"] == 3
    assert len(g("per_page=5&page=3")["items"]) == 2
    assert g("crop=Potato")["total"] == 6 and {i["crop"] for i in g("crop=Potato")["items"]} == {"Potato"}
    assert g("tier=UNCERTAIN")["total"] == 4
    assert g("q=disease%201")["total"] == 3                                                   # "Disease 1", "Disease 10", "Disease 11" (case-insensitive LIKE)
    assert g("q=%25")["total"] == 0                                                           # '%' is searched literally, not as a wildcard
    confs = [i["fused_confidence"] for i in g("sort=confidence&order=asc&per_page=12")["items"]]
    assert confs == sorted(confs)
    assert a.get("/api/me/predictions?tier=NOPE").status_code == 400
    assert "Tomato" in g("")["crops"]


def test_admin_is_separate_from_normal_users(world):
    app, a, b, ua, ub = world
    for path in ("/api/admin/overview", "/api/admin/users", "/api/admin/audit"):
        assert a.get(path).status_code == 403
    assert a.post(f"/api/admin/users/{ub}/status", {"status": "suspended"}).status_code == 403
    assert sqlite3.connect(app.config["HISTORY_DB"]).execute("SELECT status FROM users WHERE id=?", (ub,)).fetchone()[0] == "active"
    denied = sqlite3.connect(app.config["HISTORY_DB"]).execute("SELECT COUNT(*) FROM audit_log WHERE action='admin_access_denied'").fetchone()[0]
    assert denied >= 4                                                                         # refused attempts are on record
    for body in ({"role": "admin"}, {"full_name": "x", "role": "admin"}):
        a.patch("/api/account/profile", body)
        a.patch("/api/account/preferences", body)
    assert sqlite3.connect(app.config["HISTORY_DB"]).execute("SELECT role FROM users WHERE id=?", (ua,)).fetchone()[0] == "user"   # no API path grants admin rights


def test_admin_sees_aggregates_and_masked_users_only_and_can_suspend(world):
    app, a, b, ua, ub = world
    from backend.auth.cli import main as cli
    assert cli(["make-admin", "--email", "alice@example.com", "--db", str(app.config["HISTORY_DB"])]) == 0
    app.extensions["plantify_auth"].data.save_prediction(ub, result(), 100.0)
    ov = a.get("/api/admin/overview").get_json()["data"]
    assert ov["users_total"] == 2 and ov["predictions_total"] == 1 and ov["admins"] == 1
    users = a.get("/api/admin/users").get_json()["data"]["items"]
    blob = str(users)
    assert "bob@example.com" not in blob and "Bob" not in blob and any(u["email"] == "b***@example.com" for u in users)
    assert a.get("/api/admin/users").status_code == 200 and "predictions" not in blob
    assert a.post(f"/api/admin/users/{ub}/status", {"status": "suspended"}).status_code == 200
    assert b.get("/api/auth/me").get_json()["data"]["authenticated"] is False                 # sessions were revoked
    assert a.post(f"/api/admin/users/{ua}/status", {"status": "suspended"}).status_code == 400   # not on yourself
    log = [x["action"] for x in a.get("/api/admin/audit").get_json()["data"]["items"]]
    assert "admin_set_status" in log
    assert a.post(f"/api/admin/users/{ub}/status", {"status": "bogus"}).status_code == 400
