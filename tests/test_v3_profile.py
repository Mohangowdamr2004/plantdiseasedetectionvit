"""The v3 serving profile (default): measured three-state policy on the real-world fine-tuned checkpoints. Real checkpoints, real CLIP, real knowledge base; no accuracy is asserted here --
only that the application applies the frozen rule and never presents an uncertain or rejected image as a diagnosis."""
import io
import json
import shutil

import pytest

from tests.conftest import ROOT

NEEDED = ["ml/vit/runs/vit_b16_rw_v3/best/model.safetensors", "ml/mobilenet/runs/mnv2_rw_v3/best.pt", "ml/cnn/runs/cnn_rw_v3/best.pt", "backend/analysis_config_v3.json", "backend/rag_store/meta.json",
          "backend/field_summary_v3.json"]
PHOTOS = {"lab_a": "MP_dataset/Tomato___Early_blight/aafda29f-64e8-4f9a-8b71-d32b5ee27fef___RS_Erly.B 9431_180deg.JPG", "non_plant": "ml/field/data/digigreen/00692.jpg",
          "field": "ml/field/data/plantwild/pw_strawberry_leaf_scorch_0004.jpg"}
needs = pytest.mark.skipif(not all((ROOT / p).is_file() for p in NEEDED + list(PHOTOS.values())), reason="v3 checkpoints / config not present")
CID = {"X-Client-Id": "v3-test-client-01"}


@pytest.fixture(scope="module")
def v3(tmp_path_factory):
    from backend.app import create_app
    tmp = tmp_path_factory.mktemp("v3")
    shutil.copytree(ROOT / "backend" / "rag_store", tmp / "rag_store")
    app = create_app({"TESTING": True, "DEVICE": "cpu", "HISTORY_DB": tmp / "h.db", "FEEDBACK_DB": tmp / "f.db", "FEEDBACK_IMAGES_DIR": tmp / "fi", "RAG_STORE_DIR": tmp / "rag_store"})
    yield app, app.test_client()
    app.extensions["plantify"]["analysis"].close()


def run(c, key, **extra):
    r = c.post("/api/disease/analyze", data={"image": (io.BytesIO((ROOT / PHOTOS[key]).read_bytes()), "x.jpg"), **extra}, content_type="multipart/form-data", headers=CID)
    assert r.status_code == 200, r.get_json()
    return r.get_json()["data"]


@needs
def test_default_profile_is_v3_with_the_measured_policy(v3):
    a = v3[0].extensions["plantify"]["analysis"]
    cfg = json.load(open(ROOT / "backend" / "analysis_config_v3.json", encoding="utf-8"))
    assert a.profile == "v3" and a.own == ["vit_rw_v3", "mobilenetv2_rw_v3"]   # two-model main workflow (the Custom CNN is archived) and a.cfg["v3_policy"]["tau"] == cfg["v3_policy"]["tau"]
    pol = json.load(open(ROOT / "ml/reports/realworld_v3/policy_vit_v3.json", encoding="utf-8"))
    assert cfg["v3_policy"]["tau"] == pol["tau"] and cfg["temperatures"]["vit_rw_v3"] == pol["temperatures"][0]      # config == measured policy, nothing hand-edited


@needs
def test_non_plant_image_is_rejected_and_gets_no_diagnosis(v3):
    d = run(v3[1], "non_plant")
    assert d["status"] == "REJECTED" and d["candidate"] is None and d["models"] == [] and "recommendations" not in d


@needs
def test_confirmation_requires_the_frozen_threshold_and_uncertain_gets_no_treatment_plan(v3):
    tau = v3[0].extensions["plantify"]["analysis"].cfg["v3_policy"]["tau"]
    for k in ("lab_a", "field"):
        d = run(v3[1], k, explain="false")
        c = d["candidate"]
        if d["status"] == "CONFIRMED":
            assert c["calibrated_confidence"] >= tau and "recommendations" in d
        else:
            assert d["status"] == "UNCERTAIN" and c["calibrated_confidence"] < tau and "recommendations" not in d and d["uncertain"]["no_diagnosis_confirmed"] is True
        assert d["verification"]["rag_verification_status"] == "not_applicable" and d["visual_references"] == []      # no mismatched-space retrieval


@needs
def test_both_main_models_run_for_real_and_the_accuracy_text_separates_development_from_locked(v3):
    d = run(v3[1], "lab_a")
    assert [m["key"] for m in d["models"]] == ["vit_rw_v3", "mobilenetv2_rw_v3"] and all(len(m["per_class_scores"]) == 36 for m in d["models"])
    head = d["accuracy_context"]["external_field_evaluation"]["headline"]
    assert "development" in head and "locked" in head and "could not be evaluated" in head and "not independent" in head


@needs
def test_single_model_endpoint_applies_the_same_gate(v3):
    c = v3[1]
    for m in ("vit_rw_v3", "mobilenetv2_rw_v3", "cnn_rw_v3"):
        r = c.post("/api/disease/predict", data={"image": (io.BytesIO((ROOT / PHOTOS["non_plant"]).read_bytes()), "x.jpg"), "model": m}, content_type="multipart/form-data", headers=CID)
        d = r.get_json()["data"]
        assert r.status_code == 200 and d["prediction"] is None and d["validation"]["state"] == "NON_PLANT_IMAGE"


@needs
def test_original_v1_profile_is_still_selectable_and_unchanged():
    a = json.load(open(ROOT / "backend" / "analysis_config.json", encoding="utf-8"))
    assert a.get("profile", "v1") == "v1" and a["primary_model"] == "vit"


@needs
def test_safety_gates_are_active_report_their_values_and_never_confirm_below_threshold(v3):
    a = v3[0].extensions["plantify"]["analysis"]
    assert a.gates not in (None, False)
    for k in ("lab_a", "field"):
        d = run(v3[1], k, explain="false")
        sg = d["image_analysis"]["safety_gates"]
        assert sg["threshold_crop_agreement"] == a.gates.delta_a and 0 <= sg["crop_agreement"] <= 1 and -1 <= sg["class_similarity"] <= 1
        if d["status"] == "CONFIRMED":
            assert sg["crop_agreement"] >= sg["threshold_crop_agreement"] and sg["class_similarity"] >= sg["threshold_class_similarity"]
        if d["status"] == "UNCERTAIN" and sg["crop_agreement"] < sg["threshold_crop_agreement"]:
            assert "crop_not_supported_by_clip" in d["verification"]["reasons"] and "recommendations" not in d


@needs
def test_a_broken_gate_asset_fails_closed_nothing_is_confirmed(v3):
    a = v3[0].extensions["plantify"]["analysis"]
    saved = a.gates
    a.gates = False                       # what the service sets when the asset is missing / its hash differs
    try:
        for k in ("lab_a", "field"):
            d = run(v3[1], k, explain="false")
            assert d["status"] in ("UNCERTAIN", "REJECTED") and "recommendations" not in d
    finally:
        a.gates = saved


@needs
def test_single_model_endpoint_reports_the_safety_gates_and_fails_closed(v3):
    app, c = v3
    val = app.extensions["plantify"]["validator"] if "validator" in app.extensions["plantify"] else None
    for m in ("vit_rw_v3", "mobilenetv2_rw_v3"):
        r = c.post("/api/disease/predict", data={"image": (io.BytesIO((ROOT / PHOTOS["field"]).read_bytes()), "x.jpg"), "model": m}, content_type="multipart/form-data", headers=CID)
        d = r.get_json()["data"]
        sg = d["validation"]["checks"]["safety_gates"]
        assert r.status_code == 200 and "performed" in sg
        if d["validation"]["accepted"]:
            assert sg["performed"] is True and sg["crop_agreement"] >= sg["threshold_crop_agreement"] and sg["class_similarity"] >= sg["threshold_class_similarity"]
    if val is not None:
        saved = dict(val._gates)
        val._gates["vit_rw_v3"] = False                        # configured but unloadable -> nothing is accepted
        try:
            r = c.post("/api/disease/predict", data={"image": (io.BytesIO((ROOT / PHOTOS["lab_a"]).read_bytes()), "x.jpg"), "model": "vit_rw_v3"}, content_type="multipart/form-data", headers=CID)
            d = r.get_json()["data"]
            assert d["validation"]["accepted"] is False and d["prediction"] is None
        finally:
            val._gates.clear()
            val._gates.update(saved)


@needs
def test_each_v3_model_is_served_on_the_view_its_policy_was_fitted_on():
    """The temperature and threshold of a policy were fitted on its view (full, or the flip-averaged logits). Serving a different view would silently change the measured rates
    (a 0.03 median / 0.26 maximum confidence difference was measured for MobileNetV2 v3 before this was fixed: ml/realworld/v4/serving_parity.py)."""
    vc = json.load(open(ROOT / "backend/validation_artifacts/validation_config.json", encoding="utf-8"))["models"]
    for key, tag in (("vit_rw_v3", "vit_v3"), ("mobilenetv2_rw_v3", "mnv2_v3"), ("cnn_rw_v3", "cnn_v3")):
        pol = json.load(open(ROOT / f"ml/reports/realworld_v3/policy_{tag}.json", encoding="utf-8"))
        assert vc[key]["view"] == pol["view"] and vc[key]["thresholds"]["confidence"] == pol["tau"] and vc[key]["temperature"] == pol["temperatures"][0], key


# ------------------------------------------------------------------------------------------------ two-model main workflow (final run, 2026-11-16)
@needs
def test_models_endpoint_lists_only_the_two_main_models_and_archives_the_cnn(v3):
    c = v3[1]
    d = c.get("/api/models").get_json()["data"]
    assert d["default"] == "vit_rw_v3" and [m["key"] for m in d["models"]] == ["vit_rw_v3", "mobilenetv2_rw_v3"]
    assert [m["workflow_role"] for m in d["models"]] == ["primary", "secondary"]
    allm = {m["key"]: m for m in c.get("/api/models?all=1").get_json()["data"]["models"]}
    assert {"cnn", "cnn_rw_v3", "vit", "mobilenetv2", "vit_legacy"} <= set(allm) and allm["cnn_rw_v3"]["archived"] and not allm["cnn_rw_v3"]["main_workflow"]


@needs
def test_each_main_model_predicts_independently_with_correct_classes_and_a_rag_context(v3):
    """Both selected models load and predict on their own through the single-model endpoint; class order is the 36-class mapping; confidence is a probability; accepted results carry guidance."""
    c = v3[1]
    classes = v3[0].extensions["plantify"]["registry"].reference_classes
    seen = {}
    for m in ("vit_rw_v3", "mobilenetv2_rw_v3"):
        r = c.post("/api/disease/predict", data={"image": (io.BytesIO((ROOT / PHOTOS["lab_a"]).read_bytes()), "x.jpg"), "model": m}, content_type="multipart/form-data", headers=CID)
        d = r.get_json()["data"]
        assert r.status_code == 200 and d["model"]["key"] == m, d
        cands = d["candidates"]      # not-confirmed results list candidates (no diagnosis); confirmed ones carry `prediction` + `top_k`
        assert cands and all(x["raw_label"] in classes and 0.0 <= x["calibrated_score"] <= 1.0 for x in cands)
        assert d["prediction"] is None or d["top_k"]
        assert cands[0]["raw_label"] == "Tomato___Early_blight", (m, cands[0])      # the true class of the test photograph, by each model alone
        seen[m] = d
    assert set(seen) == {"vit_rw_v3", "mobilenetv2_rw_v3"}


@needs
def test_cnn_checkpoint_is_preserved_and_still_loads_independently(v3):
    reg = v3[0].extensions["plantify"]["registry"]
    assert reg.is_available("cnn_rw_v3") and reg.is_available("cnn")
