"""The account system inside the REAL application factory: analysis -> personal history, guests unaffected, CORS with credentials, feedback partitions, confusion-matrix data."""

import io
import json
import sqlite3

import pytest

from tests.auth_helpers import CHEAP_HASH, PASSWORD, Client, register
from tests.conftest import make_image_bytes
from tests.test_user_isolation import result as canned_result

EMAIL = "farmer@example.com"


class FakeAnalysis:
    """Stands in for the heavy three-model pipeline: this file tests the ROUTE (ownership, storage, activity), not the models."""
    cfg = {}

    def __init__(self):
        self.calls, self.boom = 0, False

    def analyze(self, image, explain=False, filename=None):
        self.calls += 1
        if self.boom:
            raise RuntimeError("model exploded")
        return canned_result()

    def available(self):
        return True

    def snapshot(self, analysis_id):
        return {"primary_label": "Tomato___Late_blight", "models": {"vit_rw_v3": "Tomato___Late_blight"}, "status": "CONFIRMED", "analysis_id": analysis_id}


class FakeQuality:
    def analyse(self, image):
        return {"summary": "ok", "blocking": [], "warnings": [], "tips": []}


@pytest.fixture()
def full(tmp_path, fixture_models):
    from backend.app import create_app
    app = create_app({"TESTING": True, "DEVICE": "cpu", "MODEL_REGISTRY_FILE": fixture_models, "HISTORY_DB": tmp_path / "history.db", "MAX_UPLOAD_MB": 1,
                      "PERFORMANCE_REPORT_FILE": tmp_path / "no_report.json", "FEEDBACK_DB": tmp_path / "feedback.db", "FEEDBACK_IMAGES_DIR": tmp_path / "fb_images",
                      "LOGIN_FAILS_PER_15MIN_IP": 500, "LOGIN_FAILS_PER_15MIN_ID": 500, "REGISTER_PER_HOUR_IP": 500, "SECRET_KEY": "k" * 32, **CHEAP_HASH})
    app.extensions["plantify"]["analysis"] = FakeAnalysis()
    app.extensions["plantify"]["quality"] = FakeQuality()
    return app


def upload(cl, retain=False, **extra):
    data = {"image": (make_image_bytes(), "leaf.jpg"), **extra}
    if retain:
        data["retain_image"] = "true"
    return cl.req("POST", "/api/disease/analyze", data=data, content_type="multipart/form-data")


def test_signed_in_analysis_is_saved_to_the_users_own_history_without_a_photograph(full):
    cl = register(full, EMAIL)
    r = upload(cl)
    assert r.status_code == 200
    body = r.get_json()["data"]
    assert body["history_saved"] is True and body["saved_prediction_id"] and body["image_retained"] is False
    h = cl.get("/api/me/predictions").get_json()["data"]
    assert h["total"] == 1
    row = h["items"][0]
    assert (row["crop"], row["disease"], row["tier"]) == ("Tomato", "Late blight", "CONFIRMED") and row["processing_ms"] == 250.5 and row["image_retained"] is False
    assert [m["key"] for m in row["model_scores"]] == ["vit_rw_v3", "mobilenetv2_rw_v3"]
    detail = cl.get(f"/api/me/predictions/{row['id']}").get_json()["data"]
    assert detail["result"]["tier"]["key"] == "CONFIRMED" and "per_class_scores" not in json.dumps(detail)      # compact, no score vectors
    assert "prediction_completed" in [a["event"] for a in cl.get("/api/me/activity").get_json()["data"]["items"]]
    assert sqlite3.connect(full.config["HISTORY_DB"]).execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0   # the anonymous table is not used for signed-in users


def test_photo_is_kept_only_with_the_preference_and_an_explicit_request(full):
    cl = register(full, EMAIL)
    assert upload(cl, retain=True).get_json()["data"]["image_retained"] is False            # asked, but the account preference is off
    cl.patch("/api/account/preferences", {"retain_images": True})
    assert upload(cl).get_json()["data"]["image_retained"] is False                          # preference on, but this request did not ask
    kept = upload(cl, retain=True).get_json()["data"]
    assert kept["image_retained"] is True
    with cl.get(f"/api/me/predictions/{kept['saved_prediction_id']}/image") as img:
        assert img.status_code == 200
    files = list((full.extensions["plantify_auth"].files_dir / "images").glob("*.jpg"))
    assert len(files) == 1


def test_failures_are_recorded_for_the_user_and_nothing_is_saved(full):
    cl = register(full, EMAIL)
    bad = cl.req("POST", "/api/disease/analyze", data={"image": (io.BytesIO(b"not an image"), "x.jpg")}, content_type="multipart/form-data")
    assert bad.status_code == 400
    full.extensions["plantify"]["analysis"].boom = True
    full.config["PROPAGATE_EXCEPTIONS"] = False
    assert upload(cl).status_code == 500
    events = [a["event"] for a in cl.get("/api/me/activity").get_json()["data"]["items"]]
    assert events.count("prediction_failed") == 2
    assert cl.get("/api/me/predictions").get_json()["data"]["total"] == 0


def test_guest_analysis_still_works_and_still_uses_the_anonymous_partition(full):
    guest = full.test_client()
    r = guest.post("/api/disease/analyze", data={"image": (make_image_bytes(), "leaf.jpg")}, content_type="multipart/form-data", headers={"X-Client-Id": "guest-client-0001"})
    assert r.status_code == 200 and r.get_json()["data"]["history_saved"] is True and r.get_json()["data"]["saved_prediction_id"] is None
    h = guest.get("/api/history", headers={"X-Client-Id": "guest-client-0001"}).get_json()["data"]
    assert h["total"] == 1
    # a signed-in user does not see (and cannot claim) that anonymous partition through the personal endpoints
    cl = register(full, EMAIL)
    assert cl.get("/api/me/predictions").get_json()["data"]["total"] == 0


def test_analysis_can_require_sign_in(full):
    full.config["REQUIRE_AUTH_FOR_ANALYSIS"] = True
    anon = full.test_client()
    r = anon.post("/api/disease/analyze", data={"image": (make_image_bytes(), "leaf.jpg")}, content_type="multipart/form-data")
    assert r.status_code == 401 and r.get_json()["error"]["code"] == "not_authenticated"
    assert full.extensions["plantify"]["analysis"].calls == 0
    cl = register(full, EMAIL)
    assert upload(cl).status_code == 200


def test_feedback_is_partitioned_per_account_not_by_a_client_supplied_id(full):
    a, b = register(full, EMAIL), register(full, "bob@example.com", name="Bob")
    r = a.post("/api/feedback", json=None, data={"analysis_id": "abc", "claimed_label": "Tomato___healthy"}, content_type="multipart/form-data", headers={"X-Client-Id": "spoofed-client-id"})
    assert r.status_code == 201
    uid_a = a.get("/api/auth/me").get_json()["data"]["user"]["id"]
    fb = full.extensions["plantify"]["feedback"]
    assert [x["claimed_label"] for x in fb.list_for_client(f"user-{uid_a}")] == ["Tomato___healthy"] and fb.list_for_client("spoofed-client-id") == []   # stored under the ACCOUNT, not the header
    assert len(a.get("/api/feedback").get_json()["data"]["items"]) == 1
    assert b.get("/api/feedback", headers={"X-Client-Id": f"user-{uid_a}"}).get_json()["data"]["items"] == []      # another account cannot read it with a spoofed header
    guest = full.test_client().get("/api/feedback", headers={"X-Client-Id": f"user-{uid_a}"})
    assert guest.status_code == 400                                                           # ...and neither can an anonymous caller (the 'user-' namespace is reserved)
    cl = a
    assert cl.post("/api/account/delete", {"password": PASSWORD, "confirm": "DELETE"}).status_code == 200
    assert fb.list_for_client(f"user-{uid_a}") == []                                           # feedback is removed with the account


def test_cors_allows_credentials_for_the_configured_origin_only(full):
    c = full.test_client()
    ok = c.options("/api/auth/me", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-csrf-token,content-type"})
    assert ok.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173" and ok.headers.get("Access-Control-Allow-Credentials") == "true"
    assert "x-csrf-token" in ok.headers.get("Access-Control-Allow-Headers", "").lower()
    bad = c.options("/api/auth/me", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "Access-Control-Allow-Origin" not in bad.headers
    g = c.get("/api/auth/me", headers={"Origin": "https://evil.example"})
    assert "Access-Control-Allow-Origin" not in g.headers and "Access-Control-Allow-Credentials" not in g.headers


def test_confusion_matrix_data_endpoint_is_read_only_and_matches_the_stored_evaluation(full):
    from backend.config import Config
    full.config["PERFORMANCE_REPORT_FILE"] = Config.PERFORMANCE_REPORT_FILE
    c = full.test_client()
    for name in ("vit_b16_v1", "mnv2_v1", "cnn_v1"):
        d = c.get(f"/api/model/confusion-matrix-data/{name}").get_json()["data"]
        stored = json.load(open(Config.PERFORMANCE_REPORT_FILE.parent / "eval" / name / "metrics.json", encoding="utf-8"))
        assert d["matrix"] == stored["confusion_matrix"] and d["n_test_images"] == 9645 and len(d["classes"]) == 36
        assert d["correct"] == sum(d["matrix"][i][i] for i in range(36)) and d["evidence_kind"] == "laboratory_test_split"
        assert sum(m["count"] for m in d["mistakes"]) == d["n_test_images"] - d["correct"]
        assert all(m["actual"] != m["predicted"] for m in d["mistakes"]) and d["mistakes"] == sorted(d["mistakes"], key=lambda m: (-m["count"], m["actual"], m["predicted"]))
    assert c.get("/api/model/confusion-matrix-data/..%2Fsecret").status_code in (400, 404)
    assert c.get("/api/model/confusion-matrix-data/nope").status_code == 404


def test_health_and_existing_public_endpoints_are_unchanged(full):
    c = full.test_client()
    assert c.get("/api/health").status_code == 200 and c.get("/api/models").status_code == 200 and c.get("/api/coverage").status_code == 200


def test_single_model_prediction_is_saved_for_a_signed_in_user_as_single_model_never_confirmed(full):
    cl = register(full, EMAIL)
    r = cl.req("POST", "/api/disease/predict", data={"image": (make_image_bytes(), "leaf.jpg"), "model": "vit"}, content_type="multipart/form-data")
    assert r.status_code == 200
    data = r.get_json()["data"]
    assert data["history_saved"] is True and data["saved_prediction_id"]
    row = cl.get("/api/me/predictions").get_json()["data"]["items"][0]
    assert row["tier"] == "SINGLE_MODEL" and row["status"] == "SINGLE_MODEL" and row["id"] == data["saved_prediction_id"]
    assert sqlite3.connect(full.config["HISTORY_DB"]).execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0
    # a guest keeps the original behaviour
    g = full.test_client().post("/api/disease/predict", data={"image": (make_image_bytes(), "leaf.jpg"), "model": "vit"}, content_type="multipart/form-data",
                                headers={"X-Client-Id": "guest-client-0002"})
    assert g.status_code == 200 and g.get_json()["data"]["history_saved"] is True
