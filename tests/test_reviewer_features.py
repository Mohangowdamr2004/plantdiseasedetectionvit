"""
Reviewer-feedback features: healthy-vs-diseased comparison, healthy references, explanation heat-maps (attention rollout for the
ViT, Grad-CAM for the convolutional models), confidence wording, structured source-labelled treatment guidance and
the three-model integration. API tests use the random-weight fixture models (they test the software, not accuracy); the final
test class uses the REAL trained checkpoints on CPU and is skipped automatically if they are missing.
"""

import base64
import csv
import io
import json
import re

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from backend.config import Config
from backend.services import explainability_service as xs
from backend.services.chatbot_service import ChatbotService
from backend.services.comparison_service import ComparisonService, ReferenceService
from backend.services.knowledge_base import KnowledgeBase
from backend.services.recommendation_service import RecommendationService
from ml.common.labels import crop_key, crop_of, parse_label
from tests.conftest import make_image_bytes
from tests.test_api import post_image

ROOT = Config.PROJECT_ROOT
CONF_SENTENCE = ("Prediction confidence represents the model's score for its predicted class. It does not indicate the "
                 "percentage of the leaf or plant affected by disease.")
DOSAGE = re.compile(r"\d+(\.\d+)?\s*(ml|g|kg|l|oz|lb|lbs|gal|gallons?|liters?|litres?|ppm|tbsp|tsp)\b|per (acre|hectare|gallon|liter|litre)", re.I)


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase(Config.KNOWLEDGE_BASE_DIR)


@pytest.fixture(scope="module")
def refs():
    return ReferenceService(Config.REFERENCE_DIR)


@pytest.fixture(scope="module")
def recommender(kb):
    return RecommendationService(Config.DISEASE_DESCRIPTIONS_FILE, kb)


@pytest.fixture(scope="module")
def comparison(kb, refs):
    return ComparisonService(kb, refs)


def pred(raw, conf=0.9):
    info = parse_label(raw)
    return {"raw_label": raw, "plant": info["plant"], "disease": info["disease"], "is_healthy": info["is_healthy"], "confidence": conf}


def decode(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64)))


# =========================================================================================================
# 1. healthy / diseased handling + comparison content
# =========================================================================================================
def test_every_class_is_classified_healthy_or_diseased_consistently(classes, comparison):
    for raw in classes:
        c = comparison.build(pred(raw))
        assert (c["status"] == "healthy") == raw.endswith("___healthy"), raw
        assert (c["disease"] is None) == (c["status"] == "healthy")


def test_diseased_comparison_shows_disease_and_confidence_and_kb_text(comparison):
    c = comparison.build(pred("Tomato___Late_blight", 0.87))
    assert c["status"] == "diseased" and c["disease"] == "Late blight" and c["plant"] == "Tomato"
    assert c["prediction_confidence"] == 0.87
    assert c["disease_symptoms"]["available"] and "water-soaked" in c["disease_symptoms"]["text"]
    assert c["distinguishing_features"]["available"]
    assert c["healthy_appearance"]["available"] and "tomato/healthy.md" in c["healthy_appearance"]["source"]["document"]
    assert "not an automated measurement" in c["note"]


def test_healthy_comparison_has_no_disease_and_lists_warning_signs(comparison):
    c = comparison.build(pred("Apple___healthy"))
    assert c["status"] == "healthy" and c["disease"] is None
    assert c["healthy_appearance"]["available"] and "warning_signs" in c and "disease_symptoms" not in c


def test_comparison_text_is_verbatim_knowledge_base_text(kb, comparison):
    c = comparison.build(pred("Potato___Early_blight"))
    block = c["disease_symptoms"]
    doc = block["source"]["document"].split("knowledge_base/")[1]
    assert block["text"] == kb.section(doc, block["source"]["section"])


# =========================================================================================================
# 2. healthy reference selection
# =========================================================================================================
def test_twelve_crops_have_a_reference_and_orange_squash_are_reported_unavailable(refs, comparison):
    assert len(refs.refs) == 12
    for raw in ("Orange___Haunglongbing_(Citrus_greening)", "Squash___Powdery_mildew"):
        r = comparison.build(pred(raw))["reference"]
        assert r["available"] is False and "no healthy class" in r["reason"] and "image_url" not in r


def test_reference_is_for_the_same_crop_as_the_prediction(classes, comparison, refs):
    for raw in classes:
        r = comparison.build(pred(raw))["reference"]
        crop = crop_of(raw)
        if crop in ("Orange", "Squash"):
            continue
        assert r["available"] and r["crop_key"] == crop_key(crop)
        ref = refs.refs[r["crop_key"]]
        assert ref["dataset_label"] == f"{crop}___healthy" and ref["dataset_split"] == "test"
        assert r["image_url"] == f"/api/reference/healthy/{r['crop_key']}" and "not your photo" in r["caption"]


def test_reference_files_are_intact_decodable_and_hash_matches(refs):
    import hashlib
    for key, ref in refs.refs.items():
        p = refs.image_path(key)
        data = p.read_bytes()
        assert hashlib.sha256(data).hexdigest() == ref["sha256"]
        assert Image.open(io.BytesIO(data)).size == (256, 256)
        # byte-identical to the dataset file it was copied from
        assert data == (ROOT / ref["source_dataset_path"]).read_bytes()


def test_reference_selection_rule_is_reproducible_from_the_saved_predictions(refs, classes):
    """Recompute the choice from manifest.csv + the four predictions.csv files; it must equal references.json."""
    runs = {"vit": "vit_b16_v1", "mobilenetv2": "mnv2_v1", "cnn": "cnn_v1", "legacy": "legacy_vit_eval"}
    preds = {m: {r["path"]: (int(r["pred_index"]), float(r["confidence"]))
                 for r in csv.DictReader(open(ROOT / "ml/reports/eval" / run / "predictions.csv", encoding="utf-8"))}
             for m, run in runs.items()}
    manifest = [r for r in csv.DictReader(open(ROOT / "ml/data/manifest.csv", encoding="utf-8")) if r["split"] == "test"]
    for key, ref in refs.refs.items():
        idx = classes.index(ref["healthy_class"])
        eligible = [r["path"] for r in manifest if r["label"] == ref["healthy_class"]
                    and all(preds[m][r["path"]][0] == idx for m in runs)]
        best = max(eligible, key=lambda p: (min(preds[m][p][1] for m in ("vit", "mobilenetv2", "cnn")), p))
        assert ref["source_dataset_path"] == f"MP_dataset/{best}", key
        assert all(v["predicted_class"] == ref["healthy_class"] for v in ref["model_predictions"].values())


def test_tampered_reference_is_not_served(tmp_path):
    import shutil
    d = tmp_path / "refs"
    shutil.copytree(Config.REFERENCE_DIR, d)
    (d / "apple.jpg").write_bytes(b"not the verified image")
    svc = ReferenceService(d)
    assert "apple" not in svc.refs and "tomato" in svc.refs
    assert svc.for_label("Apple___healthy")["available"] is False


def test_reference_image_endpoint(client):
    r = client.get("/api/reference/healthy/tomato")
    assert r.status_code == 200 and r.mimetype == "image/jpeg"
    assert r.data == (Config.REFERENCE_DIR / "tomato.jpg").read_bytes()
    assert client.get("/api/reference/healthy/orange").status_code == 404
    assert client.get("/api/reference/healthy/..%2f..%2fapp").status_code in (400, 404)
    assert client.get("/api/reference/healthy/Tomato!").status_code in (400, 404)
    listing = client.get("/api/reference/healthy").get_json()["data"]
    assert len(listing["crops"]) == 12 and set(listing["crops_without_healthy_class"]) == {"Orange", "Squash"}


# =========================================================================================================
# 3. image upload + capture through the existing prediction API
# =========================================================================================================
@pytest.mark.parametrize("fmt,name", [("JPEG", "leaf.jpg"), ("PNG", "leaf.png"), ("WEBP", "leaf.webp")])
def test_image_upload_formats_reach_the_prediction_api(client, fmt, name):
    r = post_image(client, "cnn", data=make_image_bytes(fmt=fmt), filename=name)
    assert r.status_code == 200 and r.get_json()["data"]["prediction"]["raw_label"]


def test_camera_capture_blob_posts_like_an_upload(client):
    """The browser posts canvas.toBlob('image/jpeg') as the file 'camera-capture.jpg' in the multipart field 'image'."""
    r = post_image(client, "mobilenetv2", data=make_image_bytes((640, 480), fmt="JPEG"), filename="camera-capture.jpg")
    d = r.get_json()["data"]
    assert r.status_code == 200 and d["model"]["key"] == "mobilenetv2" and d["history_saved"] is True


# =========================================================================================================
# 4. heat-map generation, overlay dimensions, method per model
# =========================================================================================================
class Tiny(nn.Module):
    """features: identity 1x1 conv. Class-0 score = sum of activations, so the Grad-CAM peak must sit on the brightest pixel."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 1, 1, bias=False))
        nn.init.constant_(self.features[0].weight, 1.0)

    def forward(self, x):
        a = self.features(x)
        return torch.stack([a.sum((1, 2, 3)), -a.sum((1, 2, 3))], dim=1)


def test_grad_cam_peaks_where_the_evidence_is():
    x = torch.zeros(1, 1, 6, 6)
    x[0, 0, 1, 4] = 5.0
    x[0, 0, 4, 1] = 2.0
    model = Tiny().eval()
    grid, has_signal = xs.grad_cam_grid(model, x, 0, model.features)
    assert has_signal and grid.shape == (6, 6)
    assert np.unravel_index(grid.argmax(), grid.shape) == (1, 4)
    assert grid.max() == pytest.approx(1.0) and grid.min() == 0.0 and grid[4, 1] == pytest.approx(0.4)
    assert all(p.grad is None for p in model.parameters())  # no parameter gradients are accumulated


def test_grad_cam_reports_no_signal_instead_of_inventing_one():
    model = Tiny().eval()
    grid, has_signal = xs.grad_cam_grid(model, torch.zeros(1, 1, 6, 6), 0, model.features)
    assert has_signal is False and not grid.any()


def test_overlay_heatmap_and_original_have_identical_dimensions():
    for size, expected in [((300, 200), (300, 200)), ((1000, 500), (384, 192)), ((200, 800), (96, 384))]:
        img = Image.new("RGB", size, (30, 120, 40))
        original, heat, overlay = xs.render_images(img, np.random.RandomState(0).rand(14, 14))
        assert original.size == heat.size == overlay.size == expected
        assert abs(expected[0] / expected[1] - size[0] / size[1]) < 0.02  # aspect ratio preserved


def test_overlay_is_a_blend_of_original_and_heatmap():
    img = Image.new("RGB", (64, 64), (0, 0, 0))
    grid = np.zeros((4, 4))
    grid[:, 2:] = 1.0  # right half = maximum influence (dark red), left half = none (transparent)
    _, heat, overlay = xs.render_images(img, grid, alpha=0.5)
    assert heat.mode == "RGBA"
    hot, cold = heat.getpixel((60, 32)), heat.getpixel((3, 32))
    assert hot[0] >= 100 and hot[2] <= 10 and hot[3] >= 250    # maximum influence -> red end of the colormap, opaque
    assert cold[3] <= 5                                        # no influence -> transparent: the leaf is not tinted
    assert all(abs(o - 0.5 * h) <= 2 for o, h in zip(overlay.getpixel((60, 32)), hot[:3]))   # black original blended at alpha 0.5
    assert overlay.getpixel((3, 32)) == (0, 0, 0)              # untouched where nothing was influential
    assert overlay.getpixel((60, 32)) != overlay.getpixel((3, 32))


@pytest.mark.parametrize("model,method,grid_side", [("vit", "attention_rollout", 2), ("mobilenetv2", "grad_cam", 7), ("cnn", "grad_cam", 8)])
def test_each_model_returns_its_own_real_explanation(client, model, method, grid_side):
    d = post_image(client, model, data=make_image_bytes((300, 200)), extra={"explain": "true"}).get_json()["data"]
    e = d["explanation"]
    assert e["available"] is True and e["method"] == method
    assert np.asarray(e["attention_grid"]).shape == (e["grid_size"], e["grid_size"])
    if model != "vit":  # the ViT fixture is a tiny random model with its own patch grid
        assert e["grid_size"] == grid_side
    g = np.asarray(e["attention_grid"])
    assert np.isfinite(g).all() and g.min() >= 0.0 and g.max() <= 1.0
    sizes = {decode(e[k]).size for k in ("original_jpeg_base64", "heatmap_png_base64", "overlay_png_base64")}
    assert sizes == {(e["image_size"]["width"], e["image_size"]["height"])} == {(300, 200)}
    assert "not confirmed infected pixels" in e["note"] and "no infected-area percentage" in e["note"]
    assert "segmentation model" in e["note"] and "pixel-level" in e["note"]
    assert ("attention rollout" in e["method_note"].lower()) and (("only for the vit" in e["method_note"].lower()) or method == "attention_rollout")


def test_explanation_does_not_change_the_prediction(client):
    img = make_image_bytes((256, 256), color=(10, 200, 30)).getvalue()
    for model in ("vit", "mobilenetv2", "cnn"):
        plain = post_image(client, model, data=io.BytesIO(img)).get_json()["data"]["prediction"]
        with_exp = post_image(client, model, data=io.BytesIO(img), extra={"explain": "true"}).get_json()["data"]["prediction"]
        assert plain["raw_label"] == with_exp["raw_label"] and plain["confidence"] == pytest.approx(with_exp["confidence"], abs=1e-5)


def test_no_explanation_is_returned_unless_requested(client):
    for model in ("vit", "mobilenetv2", "cnn"):
        assert post_image(client, model).get_json()["data"]["explanation"] is None


def test_explanation_never_claims_infected_pixels_or_percentages(client):
    for model in ("vit", "mobilenetv2", "cnn"):
        e = post_image(client, model, extra={"explain": "true"}).get_json()["data"]["explanation"]
        assert not any(k for k in e if "percent" in k.lower() or "area" in k.lower() or "infected" in k.lower())
        assert "affected_regions" not in e and "bounding" not in json.dumps({k: v for k, v in e.items() if "base64" not in k and k != "attention_grid"})


# =========================================================================================================
# 5. confidence wording
# =========================================================================================================
@pytest.mark.parametrize("model", ["vit", "mobilenetv2", "cnn"])
def test_confidence_wording_in_every_prediction(client, model):
    d = post_image(client, model).get_json()["data"]
    assert re.fullmatch(r"Prediction confidence: \d{1,3}\.\d%", d["confidence_label"])
    assert d["confidence_label"] == f"Prediction confidence: {d['prediction']['confidence'] * 100:.1f}%"
    assert d["confidence_note"] == CONF_SENTENCE
    assert d["confidence_calibrated"] is False
    text = (d["confidence_label"] + d["confidence_note"]).lower()
    assert "severity" not in text and "infection percentage" not in text


# =========================================================================================================
# 6. structured treatment guidance: sources, missing information, no dosages
# =========================================================================================================
def test_structured_guidance_has_the_nine_parts_in_order(recommender):
    g = recommender.structured("Tomato___Late_blight")
    keys = [f["key"] for f in g["fields"]]
    assert keys == ["disease_name", "affected_crop", "symptoms", "possible_causes", "treatment_options", "prevention",
                    "management", "recovery_monitoring"]
    assert g["sources"] and g["treatment_status"] == "source_available" and g["provenance_note"]
    assert {f["key"] for f in g["extra_fields"]} == {"immediate_action", "environmental_conditions", "can_it_spread", "when_to_consult_expert"}


def test_every_field_text_is_verbatim_from_its_cited_source(kb, recommender, classes):
    for raw in classes:
        g = recommender.structured(raw)
        for f in g["fields"] + g["extra_fields"]:
            if f["status"] != "available":
                continue
            assert f["origin"] in ("knowledge_base", "disease_description_json") and f["source"]["document"] and f["source"]["section"]
            doc = f["source"]["document"]
            if f["origin"] == "knowledge_base":
                key = doc.split("knowledge_base/")[1]
                expected = {"Disease": kb.docs[key]["disease"], "Plant": kb.docs[key]["plant"]}.get(f["source"]["section"]) \
                    or kb.section(key, f["source"]["section"])
                assert f["text"] == expected, (raw, f["key"])
            assert (ROOT / doc).is_file()
        assert all((ROOT / s["document"]).is_file() for s in g["sources"])


def test_general_guidance_is_kept_separate_and_labelled(recommender):
    g = recommender.structured("Grape___Black_rot")
    assert len(g["general_guidance"]) >= 2
    assert all(f["origin"] != "general_guidance" for f in g["fields"] + g["extra_fields"])  # never mixed into the source-grounded fields
    assert any("Plantify gives no chemical dosages" in t for t in g["general_guidance"])


def test_no_dosage_numbers_or_rates_in_any_guidance(recommender, classes):
    for raw in classes:
        g = recommender.structured(raw)
        blob = " ".join([f["text"] or "" for f in g["fields"] + g["extra_fields"]] + g["general_guidance"])
        assert not DOSAGE.search(blob), raw


def test_chemical_text_carries_the_safety_note(recommender):
    g = recommender.structured("Tomato___Late_blight")
    assert g["safety_note"] and "product label" in g["safety_note"]


def _mini_kb(tmp_path, with_treatment):
    d = tmp_path / "kb" / "tomato"
    d.mkdir(parents=True)
    sections = ("# Tomato — Mystery\n\n## Plant\nTomato\n\n## Disease\nMystery Spot\n\n## Symptoms\nBrown spots.\n\n## Causes\nUnknown fungus.\n\n"
                + ("## Treatment\nRemove leaves.\n\n" if with_treatment else "") + "## Prevention\nSpace plants.\n")
    (d / "late_blight.md").write_text(sections, encoding="utf-8")
    return KnowledgeBase(tmp_path / "kb")


def test_missing_treatment_information_is_stated_not_invented(tmp_path):
    rec = RecommendationService(tmp_path / "no_such.json", _mini_kb(tmp_path, with_treatment=False))
    g = rec.structured("Tomato___Late_blight")
    t = next(f for f in g["fields"] if f["key"] == "treatment_options")
    assert g["available"] and t["status"] == "unavailable" and g["treatment_status"] == "unavailable"
    assert t["origin"] is None and t["source"] is None
    assert t["text"] == ("Reliable treatment information for this condition is not available in the Plantify knowledge base. "
                         "Please consult a local agricultural extension service.")
    mgmt = next(f for f in g["fields"] if f["key"] == "management")
    assert mgmt["status"] == "unavailable"          # also missing -> reported, not filled in
    present = next(f for f in g["fields"] if f["key"] == "symptoms")
    assert present["status"] == "available" and present["text"] == "Brown spots."


def test_unknown_class_returns_unavailable_guidance(tmp_path):
    rec = RecommendationService(tmp_path / "no_such.json", _mini_kb(tmp_path, with_treatment=True))
    g = rec.structured("Wheat___Rust")
    assert g["available"] is False and g["fields"] == [] and g["treatment_status"] == "unavailable"
    assert "not available" in g["message"]


def test_json_entry_is_used_only_as_a_labelled_fallback(tmp_path):
    (tmp_path / "d.json").write_text(json.dumps({"Tomato___Late_blight": {"Treatment": "Curated JSON treatment text."}}), encoding="utf-8")
    rec = RecommendationService(tmp_path / "d.json", _mini_kb(tmp_path, with_treatment=False))
    t = next(f for f in rec.structured("Tomato___Late_blight")["fields"] if f["key"] == "treatment_options")
    assert t["status"] == "available" and t["origin"] == "disease_description_json" and t["text"] == "Curated JSON treatment text."


def test_recovery_monitoring_is_honest_about_what_it_is(recommender):
    r = next(f for f in recommender.structured("Tomato___Late_blight")["fields"] if f["key"] == "recovery_monitoring")
    assert r["source"]["section"] == "Warning Signs" and "no recovery timeline" in r["note"]


def test_prediction_response_carries_structured_guidance_and_comparison(client):
    d = post_image(client, "cnn").get_json()["data"]
    assert d["structured_guidance"]["fields"] and d["comparison"]["status"] in ("healthy", "diseased")
    assert d["comparison"]["status"] == ("healthy" if d["prediction"]["is_healthy"] else "diseased")
    assert d["recommendation"]["sources"]            # legacy flat fields still present


# =========================================================================================================
# 7. RAG assistant source references
# =========================================================================================================
@pytest.mark.parametrize("q", ["How can I prevent tomato late blight?", "What are the symptoms of grape black rot?",
                               "Can potato early blight spread?", "How do I treat cherry powdery mildew?"])
def test_grounded_answers_cite_existing_documents_and_sections(kb, q):
    r = ChatbotService(kb).answer(q)
    assert r["grounded"] and r["sources"]
    for s in r["sources"]:
        assert (ROOT / s["document"]).is_file() and s["section"] and s["title"]
        key = s["document"].split("knowledge_base/")[1]
        assert kb.section(key, s["section"]) and kb.section(key, s["section"]) in r["answer"]


def test_fallback_answers_have_no_sources(kb):
    r = ChatbotService(kb).answer("What is the capital of France?")
    assert r["grounded"] is False and r["sources"] == []


# =========================================================================================================
# 8. all three models, end to end (random-weight fixtures: software behaviour only)
# =========================================================================================================
@pytest.mark.parametrize("model", ["vit", "mobilenetv2", "cnn"])
def test_full_response_for_each_model(client, model, classes):
    d = post_image(client, model, extra={"explain": "true"}).get_json()["data"]
    assert d["model"]["key"] == model
    assert d["prediction"]["raw_label"] in classes and len(d["top_k"]) == 3
    for key in ("comparison", "structured_guidance", "explanation", "confidence_label", "confidence_note", "recommendation"):
        assert d[key]
    assert d["explanation"]["method"] == ("attention_rollout" if model == "vit" else "grad_cam")


# =========================================================================================================
# 9. the REAL trained checkpoints (CPU). Skipped if the checkpoints are not present.
# =========================================================================================================
REAL = {k: ROOT / p for k, p in {"vit": "ml/vit/runs/vit_b16_v1/best/model.safetensors",
                                  "mobilenetv2": "ml/mobilenet/runs/mnv2_v1/best.pt", "cnn": "ml/cnn/runs/cnn_v1/best.pt"}.items()}


@pytest.fixture(scope="module")
def real_client(tmp_path_factory):
    from backend.app import create_app
    # these tests are about explanations / comparison on the real checkpoints; image validation is covered in tests/test_validation.py
    # (with validation on, a few individual PlantVillage photos legitimately fall in a detector's rejected tail)
    return create_app({"TESTING": True, "DEVICE": "cpu", "HISTORY_DB": tmp_path_factory.mktemp("h") / "h.db", "VALIDATION_ENABLED": False}).test_client()


@pytest.mark.skipif(not all(p.is_file() for p in REAL.values()), reason="trained checkpoints not present")
class TestRealCheckpoints:
    @pytest.mark.parametrize("crop", ["apple", "tomato", "grape"])
    @pytest.mark.parametrize("model", ["vit", "mobilenetv2", "cnn"])
    def test_real_models_agree_on_healthy_references_and_explain_them(self, real_client, crop, model):
        ref = real_client.get(f"/api/reference/healthy/{crop}").data
        r = post_image(real_client, model, data=io.BytesIO(ref), filename=f"{crop}.jpg", extra={"explain": "true"}, headers={})
        d = r.get_json()["data"]
        assert d["prediction"]["raw_label"].lower().startswith(crop) and d["prediction"]["is_healthy"] is True
        assert d["comparison"]["status"] == "healthy" and d["comparison"]["reference"]["available"]
        e = d["explanation"]
        assert e["available"] and e["method"] == ("attention_rollout" if model == "vit" else "grad_cam")
        assert decode(e["overlay_png_base64"]).size == decode(e["original_jpeg_base64"]).size
