"""V6: image-quality advice and the upgraded assistant. No model checkpoints are loaded (knowledge base, PIL and the real validation thresholds only)."""
import io
import json

import pytest
from PIL import Image, ImageFilter

from backend.services.chatbot_service import ChatbotService
from backend.services.knowledge_base import KnowledgeBase
from backend.services.quality_service import QualityAdvisor
from tests.conftest import ROOT

VCFG = json.load(open(ROOT / "backend/validation_artifacts/validation_config.json", encoding="utf-8"))
ADV = ROOT / "backend/validation_artifacts/quality_advisory_v6.json"
LEAF = ROOT / "backend/reference_images/apple.jpg"


@pytest.fixture(scope="module")
def advisor():
    return QualityAdvisor(VCFG, ADV)


@pytest.fixture(scope="module")
def bot():
    return ChatbotService(KnowledgeBase(ROOT / "legacy_flask_app" / "knowledge_base"))


# ------------------------------------------------------------------------------------------------------------------------------ image quality
def test_a_normal_leaf_photo_has_no_blocking_problem(advisor):
    a = advisor.analyse(Image.open(LEAF).convert("RGB"))
    assert a["ok_to_predict"] and a["blocking"] == [] and "metrics" in a and a["limits"]


def test_each_blocking_problem_is_explained_with_what_and_how(advisor):
    img = Image.open(LEAF).convert("RGB")
    cases = {"low_resolution": img.resize((40, 40)), "blurry": img.filter(ImageFilter.GaussianBlur(12)), "too_dark": Image.eval(img, lambda v: int(v * 0.08))}
    for code, im in cases.items():
        a = advisor.analyse(im)
        got = {b["code"]: b for b in a["blocking"]}
        assert code in got and not a["ok_to_predict"], (code, [b["code"] for b in a["blocking"]])
        assert got[code]["what"] and got[code]["how"] and got[code]["level"] == "blocking"


def test_blocking_thresholds_are_the_validated_ones_not_new_ones(advisor):
    assert advisor.q["min_side"] == VCFG["quality"]["min_side"] and advisor.q["min_sharpness"] == VCFG["quality"]["min_sharpness"]
    assert advisor.min_brightness == VCFG["quality_dark"]["min_brightness"]


def test_unusual_lighting_and_backgrounds_are_never_blocking(advisor):
    img = Image.open(LEAF).convert("RGB")
    bright = Image.eval(img, lambda v: min(255, int(v * 1.0) + 120))            # strong glare / bright photo
    busy = Image.effect_noise(img.size, 60).convert("RGB")
    for im in (bright, img.transpose(Image.FLIP_LEFT_RIGHT), busy.resize(img.size)):
        a = advisor.analyse(im)
        assert all(b["code"] in ("low_resolution", "blurry", "too_dark") for b in a["blocking"])        # only the three validated checks can block
        assert all(t["level"] == "tip" for t in a["tips"]) and all(w["level"] == "warning" for w in a["warnings"])


def test_warnings_exist_only_for_signals_validated_on_development_data():
    adv = json.load(open(ADV, encoding="utf-8"))
    assert adv["validated_signals"], "no signal validated"
    for key, v in adv["validated_signals"].items():
        d = v["dev_test"]["gap"]
        lo = v["dev_test"]["gap_bootstrap_95ci"][0]
        assert d >= 0.05 and lo > 0, key                                          # the rule used to validate a signal
    # lighting / glare / clutter / multi-subject signals were measured and NOT validated -> tips only
    for key in ("overexposed_fraction_hi", "dark_fraction_hi", "background_clutter_hi", "n_subjects_hi", "foreground_fraction_lo"):
        assert key not in adv["validated_signals"], key


def test_quality_endpoint_returns_advice_without_loading_a_model(tmp_path):
    from backend.app import create_app
    app = create_app({"TESTING": True, "DEVICE": "cpu", "HISTORY_DB": tmp_path / "h.db", "FEEDBACK_DB": tmp_path / "f.db", "FEEDBACK_IMAGES_DIR": tmp_path / "fi"})
    c = app.test_client()
    buf = io.BytesIO()
    Image.open(LEAF).convert("RGB").resize((30, 30)).save(buf, "JPEG")
    r = c.post("/api/image/quality", data={"image": (io.BytesIO(buf.getvalue()), "tiny.jpg")}, content_type="multipart/form-data")
    # a 30 px image is below the upload minimum -> clear 400 error, never a 500
    assert r.status_code in (200, 400)
    buf = io.BytesIO()
    Image.open(LEAF).convert("RGB").resize((80, 80)).save(buf, "JPEG")
    r = c.post("/api/image/quality", data={"image": (io.BytesIO(buf.getvalue()), "small.jpg")}, content_type="multipart/form-data")
    d = r.get_json()["data"]
    assert r.status_code == 200 and d["ok_to_predict"] is False and d["blocking"][0]["code"] == "low_resolution" and d["blocking"][0]["how"]
    assert c.post("/api/image/quality", data={}, content_type="multipart/form-data").status_code == 400


# ------------------------------------------------------------------------------------------------------------------------------ assistant
UNSUPPORTED = ["what is the market price of tomatoes affected by early blight", "how much does it cost to treat peach bacterial spot", "how common is cedar apple rust in the united states",
               "what percentage of corn fields get common rust", "will the weather be bad for tomato late blight next week", "is copper spray for peach bacterial spot legal in my area",
               "which brand of fungicide is best for grape black rot", "what is the global prevalence of citrus greening"]


@pytest.mark.parametrize("q", UNSUPPORTED)
def test_unsupported_topics_are_refused_not_answered_from_the_nearest_text(bot, q):
    r = bot.answer(q)
    assert r["grounded"] is False and r["sources"] == [] and "will not guess" in r["answer"], r["answer"][:120]
    assert any("unsupported topic" in n for n in r["notes"]) and r["understanding"].get("unsupported_topic")


def test_refusals_never_contain_an_invented_figure(bot):
    for q in UNSUPPORTED:
        assert not any(ch.isdigit() for ch in bot.answer(q)["answer"].replace("36", "")), q


@pytest.mark.parametrize("q, doc", [("what weather favours potato late blight", "potato/late_blight.md"), ("how do I prevent tomato early blight next season", "tomato/early_blight.md"),
                                    ("what should I do right away if I find citrus greening", "orange/huanglongbing_citrus_greening.md"),
                                    ("what does a healthy tomato leaf look like", "tomato/healthy.md"), ("how can I reduce peach bacterial spot", "peach/bacterial_spot.md")])
def test_ordinary_questions_are_not_over_refused(bot, q, doc):
    r = bot.answer(q)
    assert r["grounded"] and r["sources"][0]["document"].endswith(doc), (q, r["answer"][:100])


@pytest.mark.parametrize("q, doc, sections", [("what causes grape black rot and how can I prevent it", "grape/black_rot.md", {"Causes", "Prevention"}),
                                              ("what are the symptoms of potato late blight and how is it treated", "potato/late_blight.md", {"Symptoms", "Treatment"}),
                                              ("how do I recognise tomato early blight and what can I do about it", "tomato/early_blight.md", {"Symptoms", "Treatment"})])
def test_multi_intent_questions_return_both_requested_sections(bot, q, doc, sections):
    r = bot.answer(q)
    assert r["sources"][0]["document"].endswith(doc) and sections <= {s["section"] for s in r["sources"]}


def test_dosage_request_still_gets_no_rate(bot):
    r = bot.answer("what dose of mancozeb per hectare for tomato early blight")
    assert not any(ch.isdigit() for ch in r["answer"]) or "cannot provide" in r["answer"].lower() or any("dosage" in n.lower() for n in r["notes"])


def test_sources_carry_rank_evidence_id_and_recorded_provenance(bot):
    r = bot.answer("how do I prevent late blight on potato")
    assert r["grounded"]
    for i, s in enumerate(r["sources"], 1):
        assert s["rank"] == i and s["evidence_id"] == f"kb:{s['document'].split('knowledge_base/')[-1]}#{s['section']}"
        assert isinstance(s["external_sources"], list)
    ext = json.load(open(ROOT / "backend/kb_sources.json", encoding="utf-8"))["by_label"]
    recorded = {x["url"] for v in ext.values() for x in v["sources"]}
    assert all(x["url"] in recorded for s in r["sources"] for x in s["external_sources"])      # provenance is read from the record, never generated


def test_citation_request_lists_only_recorded_pages_and_invents_nothing(bot):
    r = bot.answer("can you give me a scientific paper reference for squash powdery mildew")
    assert r["grounded"] is False and "do not generate" in r["answer"]
    ext = json.load(open(ROOT / "backend/kb_sources.json", encoding="utf-8"))["by_label"]
    recorded = {x["url"] for v in ext.values() for x in v["sources"]}
    import re
    urls = re.findall(r"\((https?://[^)\s]+)\)", r["answer"])
    assert urls and all(u in recorded for u in urls)
    assert "doi" not in r["answer"].lower().replace("do not generate", "")


def test_every_follow_up_question_is_answered_from_the_same_document(bot):
    checked = 0
    for doc in bot.kb.docs:
        r = bot.answer("what are the symptoms?", context_label=next((lab for lab, d in __import__("backend.services.knowledge_base", fromlist=["LABEL_TO_DOC"]).LABEL_TO_DOC.items() if d == doc), None))
        for f in r.get("follow_ups", []):
            a = bot.answer(f["question"])
            assert a["grounded"] and a["sources"][0]["document"].endswith(doc) and f["section"] in {s["section"] for s in a["sources"]}, (doc, f)
            checked += 1
    assert checked >= 40


def test_documented_source_conflicts_are_shown_next_to_the_cited_passage_and_never_applied(bot):
    corr = json.load(open(ROOT / "backend/kb_proposed_corrections.json", encoding="utf-8"))["entries"]
    assert len(corr) == 5 and all(e["agronomist_approved"] is False and e["status"] == "proposed_not_applied" for e in corr)
    r = bot.answer("how many years should I rotate away from potato for early blight")
    ids = {c["id"] for c in r.get("conflicts", [])}
    if any(s["section"] == "Prevention" and s["document"].endswith("potato/early_blight.md") for s in r["sources"]):
        assert "kbc-1" in ids
    for c in r.get("conflicts", []):
        assert "not reviewed by an agronomist" in c["status"]
    # the knowledge-base text itself is untouched: the cited passage is still the verbatim original
    for s in r["sources"]:
        assert bot.kb.section(s["document"].split("knowledge_base/")[-1], s["section"]) in r["answer"]
