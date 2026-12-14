"""
Image validation / OOD handling tests.
Part A-C: pure logic (decision rules, scores, calibration, quality) with synthetic data.
Part D:   the API with random-weight fixture models and a SYNTHETIC validation config whose thresholds force each response state.
          (They test the software paths and the "no diagnosis for a rejected image" guarantee, not detection accuracy.)
Part E:   REAL artifacts + REAL checkpoints + REAL images (reference photos, the unrelated-image collection, degraded images).
          Skipped automatically if the artifacts / collections / checkpoints are not present.
"""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from backend.config import Config
from backend.services.chatbot_service import ChatbotService
from backend.services.guidance_service import GuidanceService
from backend.services.knowledge_base import KnowledgeBase
from ml.ood import decision as D
from ml.ood import scores as S
from ml.ood.quality import min_side, quality_failures, sharpness
from tests.conftest import make_image_bytes
from tests.test_api import post_image

ROOT = Config.PROJECT_ROOT
TH = {"plant_prob": 0.5, "leaf_prob": 0.5, "ood": 0.0, "confidence": 0.8}
REQUIRED_STATES = {"SUPPORTED_PREDICTION", "HEALTHY_PREDICTION", "LOW_QUALITY_IMAGE", "NON_PLANT_IMAGE", "UNSUPPORTED_CROP",
                   "OUT_OF_DISTRIBUTION", "UNCERTAIN_PREDICTION", "VALIDATION_ERROR"}


def dec(**kw):
    base = dict(quality_failures=[], plant_prob=0.9, leaf_prob=0.9, ood_score=1.0, calibrated_confidence=0.95, predicted_healthy=False, thresholds=TH)
    base.update(kw)
    return D.decide(**base)


# =========================================================================================================
# A. decision rules
# =========================================================================================================
def test_all_eight_required_states_exist_with_exact_names():
    assert set(D.ALL_STATES) == REQUIRED_STATES and set(D.ACCEPTED_STATES) == {"SUPPORTED_PREDICTION", "HEALTHY_PREDICTION"}


@pytest.mark.parametrize("kw,state", [
    ({}, "SUPPORTED_PREDICTION"),
    ({"predicted_healthy": True}, "HEALTHY_PREDICTION"),
    ({"quality_failures": ["blurry"]}, "LOW_QUALITY_IMAGE"),
    ({"quality_failures": ["low_resolution"]}, "LOW_QUALITY_IMAGE"),
    ({"plant_prob": 0.1}, "NON_PLANT_IMAGE"),
    ({"ood_score": -1.0, "leaf_prob": 0.9}, "UNSUPPORTED_CROP"),
    ({"ood_score": -1.0, "leaf_prob": 0.1}, "OUT_OF_DISTRIBUTION"),
    ({"calibrated_confidence": 0.3}, "UNCERTAIN_PREDICTION"),
])
def test_each_decision_state_is_reachable(kw, state):
    assert dec(**kw)[0] == state


def test_check_precedence_quality_then_plant_then_domain_then_uncertainty():
    assert dec(quality_failures=["blurry"], plant_prob=0.0, ood_score=-9, calibrated_confidence=0.0)[0] == "LOW_QUALITY_IMAGE"
    assert dec(plant_prob=0.0, ood_score=-9, calibrated_confidence=0.0)[0] == "NON_PLANT_IMAGE"
    assert dec(ood_score=-9, calibrated_confidence=0.0)[0] in ("UNSUPPORTED_CROP", "OUT_OF_DISTRIBUTION")
    assert dec(calibrated_confidence=0.0)[0] == "UNCERTAIN_PREDICTION"


def test_high_confidence_never_rescues_an_out_of_distribution_image():
    """The softmax/confidence value alone must not decide in-distribution-ness."""
    for conf in (0.99, 0.999999, 1.0):
        assert dec(ood_score=-5.0, calibrated_confidence=conf)[0] in ("UNSUPPORTED_CROP", "OUT_OF_DISTRIBUTION")
        assert dec(plant_prob=0.01, calibrated_confidence=conf)[0] == "NON_PLANT_IMAGE"


def test_a_skipped_check_is_skipped_not_passed_by_default_values():
    assert dec(plant_prob=None, leaf_prob=None)[0] == "SUPPORTED_PREDICTION"           # plant-presence detector unavailable -> check skipped
    assert dec(plant_prob=None, leaf_prob=None, ood_score=-1.0)[0] == "OUT_OF_DISTRIBUTION"
    assert dec(ood_score=None)[0] == "SUPPORTED_PREDICTION"


# =========================================================================================================
# B. scores, calibration, operating points
# =========================================================================================================
@pytest.fixture(scope="module")
def clusters():
    rng = np.random.RandomState(0)
    means = rng.randn(5, 16) * 6
    y = rng.randint(0, 5, 2000)
    x = means[y] + rng.randn(2000, 16)
    return means, x.astype(np.float32), y


def test_mahalanobis_scores_separate_in_distribution_from_far_points(clusters):
    means, x, y = clusters
    det = S.Mahalanobis(0.01).fit(x, y, 5)
    id_pts = (means[np.random.RandomState(1).randint(0, 5, 300)] + np.random.RandomState(2).randn(300, 16)).astype(np.float32)
    far = (np.random.RandomState(3).randn(300, 16) * 12 + 30).astype(np.float32)
    assert S.auroc(det.score(id_pts), det.score(far)) > 0.999
    assert det.score(id_pts).mean() > det.score(far).mean()


def test_mahalanobis_state_roundtrip_gives_identical_scores(clusters):
    _, x, y = clusters
    det = S.Mahalanobis(0.05).fit(x, y, 5)
    again = S.Mahalanobis.from_state(det.state())
    np.testing.assert_allclose(again.score(x[:50]), det.score(x[:50]), rtol=1e-4)
    cos = S.CosinePrototype().fit(x, y, 5)
    np.testing.assert_allclose(S.CosinePrototype.from_state(cos.state()).score(x[:50]), cos.score(x[:50]), rtol=1e-5)


def test_energy_and_max_logit_rank_confident_logits_higher():
    confident, flat = np.array([[10.0, 0, 0, 0]]), np.array([[0.1, 0.1, 0.1, 0.1]])
    assert S.energy(confident)[0] > S.energy(flat)[0] and S.max_logit(confident)[0] > S.max_logit(flat)[0] and S.msp(confident)[0] > S.msp(flat)[0]


def test_temperature_scaling_recovers_a_known_temperature_and_reduces_ece():
    rng = np.random.RandomState(0)
    z = rng.randn(6000, 10) * 3
    T0 = 2.5                                                    # the labels are drawn from softmax(z / T0): a model that is over-confident by factor T0
    p = np.exp(z / T0)
    p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(10, p=row) for row in p])
    T = S.fit_temperature(z, y)
    assert abs(T - T0) < 0.2
    conf_raw, conf_cal = np.exp(z).max(1) / np.exp(z).sum(1), (np.exp(z / T).max(1) / np.exp(z / T).sum(1))
    correct = z.argmax(1) == y
    assert S.ece(conf_cal, correct) < S.ece(conf_raw, correct)
    assert S.nll(z, y, T) < S.nll(z, y, 1.0)


def test_threshold_for_retention_keeps_the_requested_share_of_id_scores():
    s = np.random.RandomState(0).randn(10000)
    for r in (0.9, 0.95, 0.99):
        th = S.threshold_for_retention(s, r)
        assert abs(S.accept_rate(s, th) - r) < 0.002


def test_auroc_bounds():
    assert S.auroc(np.array([2.0, 3, 4]), np.array([0.0, 1, 1.5])) == 1.0
    assert S.auroc(np.array([0.0, 1]), np.array([2.0, 3])) == 0.0


# =========================================================================================================
# C. quality
# =========================================================================================================
def textured(size=(256, 256), seed=0):
    return Image.fromarray(np.random.RandomState(seed).randint(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def test_blur_lowers_sharpness_monotonically_and_flat_images_have_none():
    img = textured()
    values = [sharpness(img)] + [sharpness(img.filter(ImageFilter.GaussianBlur(s))) for s in (1, 2, 4, 8)]
    assert all(a > b for a, b in zip(values, values[1:]))
    assert sharpness(Image.new("RGB", (256, 256), (10, 120, 30))) == 0.0


def test_quality_failures_report_the_specific_check():
    th = {"min_side": 100, "min_sharpness": 50.0}
    assert quality_failures(textured((256, 256)), th) == []
    assert quality_failures(textured((64, 256)), th) == ["low_resolution"]
    assert "blurry" in quality_failures(Image.new("RGB", (256, 256), (5, 5, 5)), th)
    assert min_side(textured((300, 200))) == 200


def test_basic_quality_checks_do_not_establish_plant_presence():
    """A sharp, large photograph of anything passes the quality checks: they say nothing about plants (documented limitation)."""
    noise = textured((512, 512))
    assert quality_failures(noise, {"min_side": 128, "min_sharpness": 10.0}) == []


# =========================================================================================================
# D. the API with synthetic validation configs
# =========================================================================================================
class FakeClip:
    def __init__(self, plant, leaf):
        self.plant, self.leaf = plant, leaf

    def scores(self, images):
        return {"plant": np.array([self.plant]), "leaf": np.array([self.leaf])}


@pytest.fixture()
def vclient(app, fixture_models):
    """Test client whose validator uses a synthetic config for the fixture CNN; tweak with set(**overrides)."""
    spec = json.load(open(fixture_models, encoding="utf-8"))["models"]["cnn"]
    sha = hashlib.sha256(Path(spec["path"]).read_bytes()).hexdigest()
    validator = app.extensions["plantify"]["validator"]

    def set_(ood=-1e9, confidence=-1.0, min_side=64, min_sharp=-1.0, plant=0.9, leaf=0.9):
        validator.config = {"quality": {"min_side": min_side, "min_sharpness": min_sharp}, "clip": {"thresholds": {"plant_prob": 0.5, "leaf_prob": 0.5}},
                            "models": {"cnn": {"checkpoint": spec["path"], "checkpoint_sha256": sha, "method": "energy", "temperature": 1.0,
                                               "thresholds": {"ood": ood, "confidence": confidence},
                                               "operating_point": {"retention": 0.95, "dev_far": 0.0, "meets_target": True}, "artifact": None}}}
        validator._ok.clear(), validator._scorers.clear()
        validator._clip = FakeClip(plant, leaf)
    set_()
    client = app.test_client()
    client.set_ = set_
    return client


def predict(client, **extra):
    return post_image(client, "cnn", extra=extra).get_json()["data"]


def test_accepted_prediction_carries_a_validation_block_and_is_stored(vclient):
    d = predict(vclient)
    assert d["validation"]["performed"] and d["validation"]["accepted"] is True
    assert d["validation"]["state"] == ("HEALTHY_PREDICTION" if d["prediction"]["is_healthy"] else "SUPPORTED_PREDICTION")
    assert d["prediction"] and d["recommendation"] and d["structured_guidance"] and d["comparison"] and d["history_saved"] is True
    c = d["validation"]["checks"]
    assert set(c) == {"readable", "quality", "plant_presence", "domain", "safety_gates", "uncertainty"} and c["plant_presence"]["performed"]
    assert "does not make the diagnosis certain" in d["validation"]["message"] and "severity" in d["validation"]["message"]


@pytest.mark.parametrize("setting,state", [
    ({"min_side": 10_000}, "LOW_QUALITY_IMAGE"),
    ({"min_sharp": 1e9}, "LOW_QUALITY_IMAGE"),
    ({"plant": 0.01}, "NON_PLANT_IMAGE"),
    ({"ood": 1e9, "leaf": 0.9}, "UNSUPPORTED_CROP"),
    ({"ood": 1e9, "leaf": 0.05}, "OUT_OF_DISTRIBUTION"),
    ({"confidence": 2.0}, "UNCERTAIN_PREDICTION"),
])
def test_rejected_images_get_no_diagnosis_at_all(vclient, setting, state):
    vclient.set_(**setting)
    d = predict(vclient, explain="true")
    assert d["validation"]["state"] == state and d["validation"]["accepted"] is False
    # never a confirmed disease/healthy label, treatment, comparison or heat-map for an image that failed validation
    assert d["prediction"] is None and d["top_k"] == [] and d["recommendation"] is None and d["structured_guidance"] is None
    assert d["comparison"] is None and d["explanation"] is None and d["history_saved"] is False if "history_saved" in d else True
    assert "No diagnosis is given" in d["disclaimer"]
    g = d["guidance"]
    assert g["state"] == state and g["title"] and g["why"] and "clear photograph" in g["request"]
    assert g["capture_guidance"]["origin"] == "system_guidance" and g["capture_guidance"]["sections"]
    assert len(g["supported_crops"]) == 14 and all(c["documents"] for c in g["supported_crops"])
    assert any("severity" in t for t in d["validation"]["limitations"])


def test_rejected_image_is_not_saved_in_history(vclient):
    vclient.set_(plant=0.0)
    hdr = {"X-Client-Id": "validation-client-1"}
    post_image(vclient, "cnn", headers=hdr)
    assert vclient.get("/api/history", headers=hdr).get_json()["data"]["total"] == 0


def test_uncertain_prediction_shows_only_labelled_unconfirmed_candidates(vclient):
    vclient.set_(confidence=2.0)
    d = predict(vclient)
    assert d["prediction"] is None and len(d["candidates"]) == 3
    assert all(c["confirmed"] is False and 0 <= c["calibrated_score"] <= 1 for c in d["candidates"])
    comp = d["guidance"]["candidate_comparison"]
    assert len(comp) == 3 and all(c["confirmed"] is False for c in comp)
    for c in comp:   # knowledge-base text only, with sources
        for key in ("symptoms", "distinguishing_features"):
            if c[key]["available"]:
                assert (ROOT / c[key]["source"]["document"]).is_file()


@pytest.mark.parametrize("setting", [{"min_side": 10_000}, {"plant": 0.0}, {"ood": 1e9}])
def test_other_rejections_never_leak_candidates(vclient, setting):
    vclient.set_(**setting)
    assert predict(vclient)["candidates"] == []


def test_validation_not_performed_for_checkpoints_the_detectors_were_not_fitted_for(client):
    """The default fixture models are random weights: their SHA-256 does not match any fitted detector, so validation must say it did not run."""
    d = post_image(client, "cnn").get_json()["data"]
    v = d["validation"]
    assert v["performed"] is False and v["state"] is None and v["accepted"] is None
    assert "NOT validated" in v["message"] and d["prediction"] is not None
    assert "not validated" in d["disclaimer"]


def test_detector_is_bound_to_the_exact_checkpoint(vclient, app):
    validator = app.extensions["plantify"]["validator"]
    validator.config["models"]["cnn"]["checkpoint_sha256"] = "0" * 64
    validator._ok.clear()
    v = predict(vclient)["validation"]
    assert v["performed"] is False and "not the one the validation detectors were fitted for" in v["reason"]


def test_validation_can_be_switched_off(fixture_models, tmp_path):
    from backend.app import create_app
    a = create_app({"TESTING": True, "DEVICE": "cpu", "MODEL_REGISTRY_FILE": fixture_models, "HISTORY_DB": tmp_path / "h.db",
                    "PERFORMANCE_REPORT_FILE": tmp_path / "x.json", "VALIDATION_ENABLED": False})
    v = post_image(a.test_client(), "cnn").get_json()["data"]["validation"]
    assert v["performed"] is False and "disabled" in v["reason"]


def test_unreadable_upload_is_a_validation_error_with_guidance(client):
    r = post_image(client, "cnn", data=io.BytesIO(b"definitely not an image"), filename="x.jpg")
    body = r.get_json()
    assert r.status_code == 400 and body["error"]["code"] == "invalid_image"
    assert body["error"]["details"]["state"] == "VALIDATION_ERROR"
    assert body["error"]["details"]["guidance"]["supported_crops"] and "clear photograph" in body["error"]["details"]["guidance"]["request"]


# =========================================================================================================
# D2. RAG guidance for rejected images and the assistant
# =========================================================================================================
@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase(Config.KNOWLEDGE_BASE_DIR)


def test_guidance_lists_supported_crops_from_the_knowledge_base_with_sources(kb):
    g = GuidanceService(kb, ROOT).for_state("OUT_OF_DISTRIBUTION", None)
    names = {c["crop"] for c in g["supported_crops"]}
    assert {"Tomato", "Apple", "Grape"} <= names and len(g["supported_crops"]) == 14
    tomato = next(c for c in g["supported_crops"] if c["crop"] == "Tomato")
    assert "Late Blight" in tomato["conditions"] and all((ROOT / d).is_file() for d in tomato["documents"])
    assert "legacy_flask_app/knowledge_base" in g["supported_crops_source"]


def test_capture_guidance_comes_from_the_guidance_document_and_is_labelled_system_guidance(kb):
    gs = GuidanceService(kb, ROOT)
    cg = gs.capture_guidance(min_side=123)
    assert cg["origin"] == "system_guidance" and cg["source"]["document"] == "backend/guidance/image_capture.md" and "not agronomic advice" in cg["note"]
    text = " ".join(s["text"] for s in cg["sections"])
    assert "123" in text and "{min_side}" not in text and "14" in text


def test_low_quality_guidance_names_the_failed_check(kb):
    v = {"checks": {"quality": {"failures": ["low_resolution", "blurry"], "min_side": 80, "min_side_threshold": 128, "sharpness": 3.0, "sharpness_threshold": 20.0}}, "limitations": []}
    why = GuidanceService(kb, ROOT).for_state("LOW_QUALITY_IMAGE", v)["why"]
    assert "80 px" in why and "128 px" in why and "sharpness" in why


@pytest.mark.parametrize("q", ["How should I take a photo of a leaf?", "Why was my photo rejected?", "What are the photo requirements?"])
def test_assistant_answers_photo_questions_from_the_cited_guidance_document(kb, q):
    r = ChatbotService(kb, None, GuidanceService(kb, ROOT)).answer(q)
    assert r["grounded"] and r["source_type"] == "system_guidance" and r["sources"]
    assert all(s["document"] == "backend/guidance/image_capture.md" for s in r["sources"])
    assert any("not agronomic" in n for n in r["notes"])


def test_assistant_still_answers_disease_questions_from_the_knowledge_base(kb):
    r = ChatbotService(kb, None, GuidanceService(kb, ROOT)).answer("How can I prevent tomato late blight?")
    assert r["source_type"] == "knowledge_base" and "late_blight" in r["sources"][0]["document"]


# =========================================================================================================
# E. REAL artifacts, REAL checkpoints, REAL images
# =========================================================================================================
CONFIG = Config.VALIDATION_DIR / "validation_config.json"
COLLECTION = ROOT / "ml" / "ood" / "collection" / "manifest.csv"
REAL_OK = CONFIG.is_file() and COLLECTION.is_file() and all((ROOT / p).exists() for p in
                                                            ("ml/vit/runs/vit_b16_v1/best/model.safetensors", "ml/mobilenet/runs/mnv2_v1/best.pt", "ml/cnn/runs/cnn_v1/best.pt"))
real = pytest.mark.skipif(not REAL_OK, reason="validation artifacts / OOD collection / checkpoints not present")


@pytest.fixture(scope="module")
def real_app(tmp_path_factory):
    from backend.app import create_app
    return create_app({"TESTING": True, "DEVICE": "cpu", "HISTORY_DB": tmp_path_factory.mktemp("v") / "h.db"})


def real_predict(app, data, model="mobilenetv2"):
    return post_image(app.test_client(), model, data=io.BytesIO(data), filename="x.jpg", headers={}).get_json()["data"]


def collection_rows(category, half="test", n=10):
    rows = [r for r in csv.DictReader(open(COLLECTION, encoding="utf-8")) if r["category"] == category and r["half"] == half]
    return rows[:n]


@real
@pytest.mark.parametrize("model", ["vit", "mobilenetv2", "cnn"])
def test_real_supported_leaves_are_mostly_accepted_and_every_rejection_carries_no_diagnosis(real_app, model):
    """The 12 healthy reference photographs + one diseased leaf. The detectors keep 95-99 % of in-distribution images by construction (their
    operating points), so a few individual PlantVillage images -- e.g. the apple reference for MobileNetV2 -- legitimately fall in the rejected tail;
    the claim tested is: most are accepted with the right state, and any that is not accepted has no prediction at all."""
    from backend.services.comparison_service import ReferenceService
    refs = ReferenceService(Config.REFERENCE_DIR)
    cases = [(refs.image_path(k).read_bytes(), "HEALTHY_PREDICTION", ref["healthy_class"]) for k, ref in refs.refs.items()]
    img = ROOT / "MP_dataset" / "Apple___Cedar_apple_rust" / "8817af29-8b64-4fae-be6d-f05a2eed6b85___FREC_C.Rust 3695.JPG"
    cases.append((img.read_bytes(), "SUPPORTED_PREDICTION", "Apple___Cedar_apple_rust"))
    accepted = 0
    for data, state, label in cases:
        d = real_predict(real_app, data, model)
        v = d["validation"]
        assert v["performed"] and v["checks"]["plant_presence"]["performed"]
        if v["accepted"]:
            accepted += 1
            assert v["state"] == state and d["prediction"]["raw_label"] == label
        else:
            assert d["prediction"] is None and d["recommendation"] is None and d["guidance"]["request"]
    assert accepted >= 10, f"only {accepted}/13 supported leaves were accepted for {model}"


@real
@pytest.mark.parametrize("category", ["animals", "humans", "buildings", "ground_soil", "flowers", "unfamiliar_leaves"])
def test_real_unrelated_images_are_not_confirmed_as_a_diagnosis(real_app, category):
    """Sample of 10 unrelated TEST-half images per category: at most 1 may slip through (measured FAR is a few %, see docs/TESTING_REPORT.md)."""
    rows = collection_rows(category)
    accepted = 0
    for r in rows:
        d = real_predict(real_app, (ROOT / r["path"]).read_bytes())
        assert d["validation"]["performed"]
        if d["validation"]["accepted"]:
            accepted += 1
        else:
            assert d["prediction"] is None and d["guidance"]["request"]
    assert accepted <= 1, f"{accepted}/10 {category} images were accepted as a diagnosis"


@real
def test_real_blurred_and_low_resolution_images_are_flagged_low_quality(real_app):
    from backend.services.comparison_service import ReferenceService
    cfg = json.load(open(CONFIG, encoding="utf-8"))["quality"]
    src = Image.open(ReferenceService(Config.REFERENCE_DIR).image_path("tomato"))
    buf = io.BytesIO()
    src.filter(ImageFilter.GaussianBlur(8)).save(buf, "JPEG")
    blurred = real_predict(real_app, buf.getvalue())
    assert blurred["validation"]["state"] == "LOW_QUALITY_IMAGE" and "blurry" in blurred["validation"]["checks"]["quality"]["failures"]
    buf = io.BytesIO()
    src.resize((max(64, cfg["min_side"] // 2),) * 2, Image.LANCZOS).save(buf, "JPEG")
    tiny = real_predict(real_app, buf.getvalue())
    assert tiny["validation"]["state"] == "LOW_QUALITY_IMAGE" and "low_resolution" in tiny["validation"]["checks"]["quality"]["failures"]
    assert tiny["prediction"] is None


@real
def test_runtime_scores_match_the_offline_evaluation_features(real_app):
    """The backend's embedding / OOD score for an image must equal the one computed offline from the cached features (same path end to end)."""
    feats = ROOT / "ml" / "ood" / "features" / "mobilenetv2" / "test.npz"
    if not feats.is_file():
        pytest.skip("cached features not present")
    d = np.load(feats)
    cfg = json.load(open(CONFIG, encoding="utf-8"))["models"]["mobilenetv2"]
    from backend.services.validation_service import ValidationService
    v = real_app.extensions["plantify"]["validator"]
    scorer = v._scorer("mobilenetv2")
    for i in (0, 1000, 5000):
        out = real_predict(real_app, Path(str(d["paths"][i])).read_bytes())
        assert out["validation"]["performed"]
        offline = float(scorer(d["features"][i], d["logits"][i]))
        assert out["validation"]["checks"]["domain"]["score"] == pytest.approx(offline, rel=2e-3, abs=2e-3)
    assert cfg["method"] in ("maha@0.1", "maha@0.01", "maha@0.001", "cosine", "energy", "max_logit", "msp", "msp_calibrated")
