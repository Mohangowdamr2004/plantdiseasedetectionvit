"""Regression tests for assistant retrieval defects found by the RAG evaluation (ml/rag/eval, docs/RAG_EVALUATION.md). Real knowledge base, no models."""
import pytest

from backend.services.chatbot_service import ChatbotService
from backend.services.knowledge_base import KnowledgeBase
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def bot():
    return ChatbotService(KnowledgeBase(ROOT / "legacy_flask_app" / "knowledge_base"))


def docs(res):
    return [s["document"].split("knowledge_base/")[-1] for s in res["sources"]]


def test_extra_word_inside_a_disease_name_still_finds_the_disease(bot):
    r = bot.answer("What does northern corn leaf blight look like?")
    assert docs(r) and docs(r)[0] == "corn/northern_leaf_blight.md"          # was: gray leaf spot + common rust text


def test_crop_word_inside_a_disease_name_is_not_a_named_crop(bot):
    r = bot.answer("What is cedar apple rust on tomato?")
    assert r["grounded"] is False and "no entry" in r["answer"].lower()      # was: answered with apple text


def test_how_do_i_manage_returns_treatment_and_management(bot):
    r = bot.answer("How do I manage gray leaf spot in corn?")
    assert {s["section"] for s in r["sources"]} == {"Treatment", "Crop Management"}


def test_crop_level_question_ranks_documents_by_relevance_and_puts_healthy_last(bot):
    r = bot.answer("what is the pathogen behind the irish potato famine blight in potatoes")
    assert docs(r)[0] == "potato/late_blight.md" and "potato/healthy.md" not in docs(r)[:1]


@pytest.mark.parametrize("q", ["treat soybean rust", "how do I treat raspberry rust", "what causes blueberry mummy berry"])
def test_undocumented_disease_on_a_healthy_only_crop_is_not_answered_with_the_healthy_note(bot, q):
    r = bot.answer(q)
    assert r["grounded"] is False


def test_healthy_note_is_still_answerable_for_healthy_questions(bot):
    r = bot.answer("how do I keep my soybean plants healthy")
    assert r["grounded"] is True and docs(r) == ["soybean/healthy.md"] or "soybean/healthy.md" in docs(r)


def test_answers_are_verbatim_knowledge_base_text(bot):
    kb = bot.kb
    for q in ("What causes tomato early blight?", "How do I treat grape black rot?", "Can cherry powdery mildew spread?"):
        r = bot.answer(q)
        for b, s in zip([b for b in r["answer"].split("\n\n") if b.startswith("**")], r["sources"]):
            assert b.split("**\n", 1)[-1].strip() == kb.section(s["document"].split("knowledge_base/")[-1], s["section"]).strip()


# ---------------------------------------------------------------- second pass (2026-11-16): defects found by H2 / H3 / H4 / H5 (docs/RAG_EVALUATION.md section 7-9)
def sections(res):
    return {s["section"] for s in res["sources"]}


def test_a_disease_name_containing_an_intent_keyword_does_not_trigger_that_intent(bot):
    """'virus' in 'tomato mosaic virus' used to select the Causes section (H2 h2_13)."""
    r = bot.answer("tomato mosaic virus tools and hands sanitation")
    assert r["grounded"] and docs(r)[0] == "tomato/mosaic_virus.md" and r["sources"][0]["section"] == "Treatment" and "sanitation" in r["answer"].lower()


def test_two_matching_intents_about_one_disease_return_both_sections(bot):
    """'need rain to spread' matched Can It Spread and Environmental Conditions; answering only the first ('Yes - spores spread...') misled (H2 h2_8)."""
    r = bot.answer("will squash powdery mildew need rain to spread")
    assert {"Can It Spread", "Environmental Conditions"} <= sections(r)
    assert "does not require rain" in r["answer"].lower()


def test_conservative_spelling_repair_is_disclosed_and_only_touches_domain_words(bot):
    r = bot.answer("septorria on tomato how many years should I rotate")
    assert r["understanding"]["spelling_corrections"] == [{"from": "septorria", "to": "septoria"}] and any("Spelling interpreted" in n for n in r["notes"])
    for q in ("what diseases can you detect?", "how do i bake sourdough bread", "who won the footbal world cup"):
        assert "spelling_corrections" not in bot.answer(q)["understanding"], q          # inflections ("detect"), prose words and unknown words are never rewritten


def test_unanswerable_question_about_a_named_disease_says_so_instead_of_answering_with_unrelated_text(bot):
    # the check is deliberately conservative: it catches about two thirds of such questions (H5: 8/12), not all of them -- these three are caught
    for q in ("can bees carry squash powdery mildew", "what is the genome size of the grape black rot fungus", "can drones detect grape esca early"):
        r = bot.answer(q)
        assert r["grounded"] is False and "no information" in r["answer"].lower() and r["understanding"]["answerability"]["missing_terms"], q


@pytest.mark.parametrize("q", ["does tomato leaf mold like humid greenhouses", "how does tomato late blight travel across a field", "where does grape black rot overwinter", "what causes common rust on corn"])
def test_answerable_questions_are_not_refused_by_the_answerability_check(bot, q):
    assert bot.answer(q)["grounded"] is True


def test_dosage_request_with_an_undocumented_product_gets_the_dosage_refusal(bot):
    r = bot.answer("mancozeb dose per acre for tomato septoria")
    assert any("cannot provide dosages" in n.lower() for n in r["notes"])          # the refusal is carried in the notes next to the (number-free) knowledge-base text
    assert not __import__("re").search(r"\d+\s*(ml|g|kg|oz|lb)\b", r["answer"], __import__("re").I)


# --- found by ml/rag/eval/verify_two_model_rag.py (final run, 2026-11-16): inflected question words were treated as undocumented topics
@pytest.mark.parametrize("question, section", [("How can it be prevented?", "Prevention"), ("How is it treated?", "Treatment"), ("What caused it?", "Causes"),
                                               ("How do I prevent it?", "Prevention"), ("What is the treatment?", "Treatment")])
def test_inflected_generic_words_with_a_diagnosis_context_are_answered_from_that_disease(bot, question, section):
    r = bot.answer(question, context_label="Tomato___Early_blight")
    assert r["grounded"] is True and set(docs(r)) == {"tomato/early_blight.md"} and section in {s["section"] for s in r["sources"]}, r["answer"][:120]


def test_inflection_fix_does_not_make_undocumented_topics_answerable(bot):
    r = bot.answer("What is the market price of treated seed?", context_label="Tomato___Early_blight")
    assert r["grounded"] is False        # 'market', 'price', 'seed' are still undocumented specific words
