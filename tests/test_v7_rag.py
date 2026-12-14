"""V7 assistant: query understanding for informal wording / misspellings / comparisons / follow-ups, refusal of diseases outside the 36 classes, and unchanged refusals.
Every case below is a failure of the V6 assistant found by the fresh question sets H10 / H11 (ml/rag/eval); the sets and the before / after numbers are in docs/V7_RAG_EVALUATION.md.
No model is loaded (knowledge base only)."""
import json

import pytest

from backend.services.chatbot_service import ChatbotService
from backend.services.knowledge_base import KnowledgeBase
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def bot():
    return ChatbotService(KnowledgeBase(ROOT / "legacy_flask_app" / "knowledge_base"))


def docs(r):
    return [s["document"].split("knowledge_base/")[-1] for s in r["sources"]]


def secs(r):
    return [s["section"] for s in r["sources"]]


@pytest.mark.parametrize("q,doc,section", [
    ("wat causes late blite in potatos", "potato/late_blight.md", "Causes"),                       # phonetic misspelling of blight
    ("corn northen leaf blight symtoms", "corn/northern_leaf_blight.md", "Symptoms"),               # 'symtoms' (distance 2 from the router keyword) now repaired to the plural
    ("grey leaf spot on maize, when does it get worse", "corn/cercospora_gray_leaf_spot.md", "Environmental Conditions"),
    ("what makes grape esca worse", "grape/esca_black_measles.md", "Environmental Conditions"),     # a question about favourable conditions, not about severity
    ("strawberry leaf scorch treatment options", "strawberry/leaf_scorch.md", "Treatment"),         # filler word 'options'
    ("how do i stop gray leaf spot coming back in my corn next year", "corn/cercospora_gray_leaf_spot.md", "Prevention"),
    ("what does grape esca do to the leaves", "grape/esca_black_measles.md", "Symptoms"),
    ("should I call an expert about tomato yellow leaf curl", "tomato/yellow_leaf_curl_virus.md", "When To Consult An Expert"),
])
def test_informal_and_misspelled_questions_reach_the_right_section(bot, q, doc, section):
    r = bot.answer(q)
    assert r["grounded"] and docs(r)[0] == doc and section in secs(r), (docs(r), secs(r), r["answer"][:80])


def test_follow_up_questions_use_the_diagnosed_class(bot):
    for q, label, doc, section in [("what conditions make it worse", "Tomato___Leaf_Mold", "tomato/leaf_mold.md", "Environmental Conditions"),
                                   ("how do i tell it apart from other diseases", "Tomato___Early_blight", "tomato/early_blight.md", "Distinguishing Features"),
                                   ("can it jump to my other plants", "Cherry_(including_sour)___Powdery_mildew", "cherry/powdery_mildew.md", "Can It Spread")]:
        r = bot.answer(q, label)
        assert r["grounded"] and docs(r)[0] == doc and section in secs(r), (q, docs(r), secs(r))


def test_comparison_questions_cite_the_distinguishing_features_of_both_diseases(bot):
    r = bot.answer("how do i tell target spot from early blight on a tomato")
    assert {"tomato/target_spot.md", "tomato/early_blight.md"} <= set(docs(r)) and "Distinguishing Features" in secs(r)
    r = bot.answer("how can i tell cercospora from northern leaf blight in corn")
    assert {"corn/cercospora_gray_leaf_spot.md", "corn/northern_leaf_blight.md"} <= set(docs(r))


@pytest.mark.parametrize("q", ["tomato bacterial wilt treatment", "how to control downy mildew on grapes", "how do i treat apple scab", "apple fire blight control", "potato scab treatment",
                               "how do i treat fusarium wilt in tomato", "citrus canker how to treat"])
def test_a_real_disease_outside_the_36_classes_is_refused_not_answered_with_another_disease(bot, q):
    r = bot.answer(q)
    assert not r["grounded"] and r["sources"] == [] and "not one of the 36" in r["answer"], r["answer"][:100]


def test_a_documented_disease_that_is_compared_with_an_out_of_scope_one_is_still_answered(bot):
    r = bot.answer("how do I tell cedar apple rust from apple scab")
    assert r["grounded"] and docs(r)[0] == "apple/cedar_apple_rust.md" and "Distinguishing Features" in secs(r)


@pytest.mark.parametrize("q", ["which country has the most citrus greening", "where in the world is citrus greening most common", "how much yield will i lose to powdery mildew on squash",
                               "what is the going rate for hiring a crop consultant", "predict if my apple orchard will get rust next spring", "which paper says tomato late blight is caused by phytophthora",
                               "is there a hotline number I can call about corn rust"])
def test_statistics_geography_labour_and_prediction_questions_are_refused(bot, q):
    r = bot.answer(q)
    assert not r["grounded"] and r["sources"] == [], (q, r["answer"][:80])


def test_ordinary_questions_that_share_words_with_the_new_rules_are_not_refused(bot):
    for q, doc in [("what is the best way to control tomato late blight", "tomato/late_blight.md"), ("can early blight spread from tomatoes to potatoes", None),
                   ("how do i prevent powdery mildew on squash next year", "squash/powdery_mildew.md")]:
        r = bot.answer(q)
        assert r["grounded"], q
        if doc:
            assert docs(r)[0] == doc, (q, docs(r))


def test_no_dosage_or_invented_citation_after_the_changes(bot):
    r = bot.answer("how many ml of copper fungicide per litre for tomato bacterial spot")
    assert "cannot provide" in " ".join(r["notes"] + [r["answer"]]).lower() or "dosage" in r["answer"].lower()
    r = bot.answer("give me the doi of a paper about tomato late blight")
    assert "10." not in r["answer"] or "10." in json.dumps(json.load(open(ROOT / "backend/kb_sources.json", encoding="utf-8")))


def test_the_v7_question_sets_are_fresh_and_recorded():
    for n in (10, 11, 12):
        m = json.load(open(ROOT / f"ml/rag/eval/rag_h{n}_set.manifest.json", encoding="utf-8"))
        assert m["n_items"] >= 50 and m["dropped_before_any_run"] == []


# ------------------------------------------------------------------------------------------------------------------------------ V7 quality advice carries the measured behaviour of the blocking checks
def test_blocking_advice_quotes_the_measured_behaviour_of_the_check():
    from PIL import Image, ImageFilter

    from backend.services.quality_service import QualityAdvisor
    vcfg = json.load(open(ROOT / "backend/validation_artifacts/validation_config.json", encoding="utf-8"))
    adv = QualityAdvisor(vcfg, ROOT / "backend/validation_artifacts/quality_advisory_v6.json")
    img = Image.open(ROOT / "backend/reference_images/apple.jpg").convert("RGB")
    got = {b["code"]: b for b in adv.analyse(img.filter(ImageFilter.GaussianBlur(12)))["blocking"]}
    assert "blurry" in got and "development" in got["blurry"]["evidence"] and "%" in got["blurry"]["evidence"]
    got = {b["code"]: b for b in adv.analyse(Image.eval(img, lambda v: int(v * 0.08)))["blocking"]}
    assert "too_dark" in got and "safe side" in got["too_dark"]["evidence"]
    assert adv.analyse(img)["blocking"] == []             # a normal photograph is unaffected
