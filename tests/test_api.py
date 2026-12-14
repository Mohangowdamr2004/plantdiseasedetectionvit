"""Flask API tests (random-weight fixture models; see conftest.py)."""

import io

import pytest

from tests.conftest import make_image_bytes

CID = {"X-Client-Id": "test-client-0001"}


def post_image(client, model=None, data=None, filename="leaf.jpg", extra=None, headers=None):
    form = {"image": (data if data is not None else make_image_bytes(), filename)}
    if model:
        form["model"] = model
    form.update(extra or {})
    return client.post("/api/disease/predict", data=form, content_type="multipart/form-data", headers=CID if headers is None else headers)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    d = r.get_json()["data"]
    assert d["status"] == "ok" and d["knowledge_base_documents"] == 36
    assert set(d["models_available"]) == {"vit", "mobilenetv2", "cnn"} and d["models_unavailable"] == ["ghost"]


def test_models_listing(client):
    d = client.get("/api/models").get_json()["data"]
    by = {m["key"]: m for m in d["models"]}
    assert d["default"] == "vit" and by["vit"]["supports_explanation"] is True
    assert by["cnn"]["supports_explanation"] is True and by["cnn"]["explanation_method"] == "grad_cam"
    assert by["vit"]["explanation_method"] == "attention_rollout" and by["mobilenetv2"]["explanation_method"] == "grad_cam"
    assert by["ghost"]["available"] is False and "unavailable_reason" in by["ghost"]


@pytest.mark.parametrize("model", ["vit", "mobilenetv2", "cnn"])
def test_predict_each_model(client, model, classes):
    r = post_image(client, model)
    assert r.status_code == 200, r.get_json()
    d = r.get_json()["data"]
    assert d["model"]["key"] == model
    assert d["prediction"]["raw_label"] in classes
    assert len(d["top_k"]) == 3
    probs = [t["confidence"] for t in d["top_k"]]
    assert probs == sorted(probs, reverse=True) and 0.0 < probs[0] <= 1.0
    assert d["recommendation"]["available"] is True and d["recommendation"]["disclaimer"]
    assert d["inference_ms"] > 0 and isinstance(d["low_confidence"], bool)


def test_default_model_is_used_when_not_specified(client):
    assert post_image(client).get_json()["data"]["model"]["key"] == "vit"


def test_vit_explanation(client):
    d = post_image(client, "vit", extra={"explain": "true"}).get_json()["data"]
    assert d["explanation"]["available"] is True and len(d["explanation"]["heatmap_png_base64"]) > 100


def test_cnn_explanation_uses_grad_cam_not_attention_rollout(client):
    d = post_image(client, "cnn", extra={"explain": "true"}).get_json()["data"]
    assert d["explanation"]["available"] is True and d["explanation"]["method"] == "grad_cam"


def test_missing_image(client):
    r = client.post("/api/disease/predict", data={"model": "cnn"}, content_type="multipart/form-data", headers=CID)
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "missing_image"


def test_invalid_image_content(client):
    r = post_image(client, "cnn", data=io.BytesIO(b"this is not an image"), filename="x.jpg")
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "invalid_image"


def test_wrong_extension(client):
    r = post_image(client, "cnn", filename="notes.txt")
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "unsupported_extension"


def test_empty_file(client):
    r = post_image(client, "cnn", data=io.BytesIO(b""))
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "empty_file"


def test_image_too_small(client):
    r = post_image(client, "cnn", data=make_image_bytes((20, 20)))
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "image_too_small"


def test_upload_too_large(client):
    r = post_image(client, "cnn", data=io.BytesIO(b"\xff\xd8" + b"0" * (2 * 1024 * 1024)))
    assert r.status_code == 413 and r.get_json()["error"]["code"] == "file_too_large"


def test_unknown_model(client):
    r = post_image(client, "resnet")
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "unknown_model"


def test_untrained_model_returns_503_not_a_fake_prediction(client):
    r = post_image(client, "ghost")
    assert r.status_code == 503 and r.get_json()["error"]["code"] == "model_unavailable"


def test_png_and_alias(client):
    r = post_image(client, "mobilenet", data=make_image_bytes(fmt="PNG"), filename="leaf.png")
    assert r.status_code == 200 and r.get_json()["data"]["model"]["key"] == "mobilenetv2"


def test_history_roundtrip(client):
    assert client.get("/api/history", headers=CID).get_json()["data"]["total"] == 0
    post_image(client, "cnn")
    post_image(client, "vit")
    d = client.get("/api/history", headers=CID).get_json()["data"]
    assert d["total"] == 2 and [i["model_key"] for i in d["items"]] == ["vit", "cnn"]  # newest first
    other = client.get("/api/history", headers={"X-Client-Id": "another-client-99"}).get_json()["data"]
    assert other["total"] == 0  # partitioned per client
    assert client.delete("/api/history", headers=CID).get_json()["data"]["deleted"] == 2
    assert client.get("/api/history", headers=CID).get_json()["data"]["total"] == 0


def test_history_requires_client_id(client):
    r = client.get("/api/history")
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "missing_client_id"
    assert client.delete("/api/history", headers={"X-Client-Id": "bad id!"}).status_code == 400


def test_history_not_saved_without_client_id_or_when_disabled(client):
    d = post_image(client, "cnn", headers={}).get_json()["data"]
    assert d["history_saved"] is False
    d = post_image(client, "cnn", extra={"save_history": "false"}).get_json()["data"]
    assert d["history_saved"] is False
    assert client.get("/api/history", headers=CID).get_json()["data"]["total"] == 0


def test_performance_without_report_is_honest(client):
    d = client.get("/api/model/performance").get_json()["data"]
    assert d["available"] is False and d["models"] == [] and "No evaluation report" in d["message"]


def test_performance_serves_real_report(client, app, tmp_path):
    import json
    report = tmp_path / "report.json"
    json.dump({"models": [{"key": "cnn", "accuracy": 0.5}], "references": [], "unavailable": []}, open(report, "w"))
    app.config["PERFORMANCE_REPORT_FILE"] = report
    d = client.get("/api/model/performance").get_json()["data"]
    assert d["available"] is True and d["models"][0]["key"] == "cnn"


def test_unknown_route_json_404(client):
    r = client.get("/api/nope")
    assert r.status_code == 404 and r.get_json()["success"] is False


def test_cors_headers_for_react_dev_server(client):
    r = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
    r = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert "Access-Control-Allow-Origin" not in r.headers


def test_production_refuses_to_start_without_secret_key(fixture_models, tmp_path):
    from backend.app import create_app
    with pytest.raises(RuntimeError, match="PLANTIFY_SECRET_KEY"):
        create_app({"ENV": "production", "SECRET_KEY": None, "DEVICE": "cpu", "MODEL_REGISTRY_FILE": fixture_models,
                    "HISTORY_DB": tmp_path / "h.db"})


def test_dev_secret_key_is_random_not_hardcoded(fixture_models, tmp_path):
    from backend.app import create_app
    cfg = {"SECRET_KEY": None, "DEVICE": "cpu", "MODEL_REGISTRY_FILE": fixture_models}
    a = create_app({**cfg, "HISTORY_DB": tmp_path / "a.db"}).config["SECRET_KEY"]
    b = create_app({**cfg, "HISTORY_DB": tmp_path / "b.db"}).config["SECRET_KEY"]
    assert a and b and a != b and a != "your_default_secret_key"


def test_security_headers_present(client):
    r = client.get("/api/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["Cache-Control"] == "no-store"


def test_pixel_budget_is_enforced_explicitly(client, app):
    app.config["MAX_IMAGE_PIXELS"] = 10_000  # 100x100; the 256x256 test image exceeds it
    r = post_image(client, "cnn")
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "image_too_large"


def test_history_stores_only_a_sanitised_filename(client):
    cid = "client-sanitise-1"
    post_image(client, "cnn", filename="../../etc/passwd.jpg", headers={"X-Client-Id": cid})
    name = client.get("/api/history", headers={"X-Client-Id": cid}).get_json()["data"]["items"][0]["filename"]
    assert "/" not in name and ".." not in name


def test_confusion_matrix_route_rejects_path_traversal(client):
    for bad in ("..%2f..%2fsecret", "a..b/../x", "x" * 100):
        assert client.get(f"/api/model/confusion-matrix/{bad}").status_code in (400, 404)
