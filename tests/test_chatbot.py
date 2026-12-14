"""Agricultural assistant tests: grounding, scoping, fallback and the no-dosage safety rule."""

import re

import pytest

from backend.config import Config
from backend.services.chatbot_service import ChatbotService
from backend.services.knowledge_base import LABEL_TO_DOC, KnowledgeBase


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase(Config.KNOWLEDGE_BASE_DIR)


INTENT_CKPT = Config.INTENT_MODEL_FILE


@pytest.fixture(scope="module", params=["keyword-only", "keyword+gru"])
def bot(kb, request):
    """Every behavioural test below runs with and without the GRU intent model."""
    if request.param == "keyword-only":
        return ChatbotService(kb)
    if not INTENT_CKPT.is_file():
        pytest.skip("GRU intent checkpoint not trained yet")
    from ml.chatbot.intent_model import IntentModel
    return ChatbotService(kb, IntentModel.load(INTENT_CKPT))


def test_every_class_maps_to_an_existing_document(kb, classes):
    assert set(LABEL_TO_DOC) == set(classes)
    for label in classes:
        assert kb.doc_for_label(label), label


def test_symptom_question_is_grounded_in_the_right_document(bot):
    r = bot.answer("What are the symptoms of tomato late blight?")
    assert r["grounded"] and r["answer_type"] == "knowledge_base"
    assert r["sources"][0]["document"].endswith("tomato/late_blight.md") and r["sources"][0]["section"] == "Symptoms"


def test_answer_text_is_verbatim_knowledge_base_text(bot, kb):
    r = bot.answer("How can I prevent early blight on tomato?")
    body = kb.section("tomato/early_blight.md", "Prevention")
    assert body and body in r["answer"]


def test_diagnosis_context_scopes_the_answer(bot):
    r = bot.answer("How do I treat it?", context_label="Potato___Early_blight")
    assert r["grounded"] and r["sources"][0]["document"].endswith("potato/early_blight.md")


def test_explicit_crop_in_question_overrides_context(bot):
    r = bot.answer("How do I prevent grape black rot?", context_label="Potato___Early_blight")
    assert r["sources"][0]["document"].endswith("grape/black_rot.md")


def test_synonyms_resolve(bot):
    r = bot.answer("What causes northern leaf blight in maize?")
    assert r["sources"][0]["document"].endswith("corn/northern_leaf_blight.md")


def test_disease_listing_for_crop(bot):
    r = bot.answer("Which diseases affect tomato?")
    assert r["grounded"] and "Late Blight" in r["answer"] and r["answer_type"] == "knowledge_base"


def test_healthy_crop_best_practice(bot):
    r = bot.answer("How do I keep my grape vines healthy?")
    assert r["grounded"]


@pytest.mark.parametrize("q", ["What is the capital of France?", "Who won the football match?", "asdf qwer zxcv", "tell me a joke"])
def test_off_topic_questions_fall_back_without_guessing(bot, q):
    r = bot.answer(q)
    assert r["grounded"] is False and r["answer_type"] == "fallback" and r["sources"] == []
    assert "will not guess" in r["answer"]
    assert r["suggestions"]["crops"]


@pytest.mark.parametrize("q", [
    "How much mancozeb per litre should I mix for tomato early blight?",
    "What is the dosage of fungicide for potato late blight?",
    "Give me the application rate per hectare for copper spray on pepper bacterial spot",
])
def test_dosage_questions_get_no_numbers_and_a_refusal_note(bot, q):
    r = bot.answer(q)
    assert any("cannot provide dosages" in n for n in r["notes"])
    # the answer is KB text only: it must not contain an application-rate style quantity
    assert not re.search(r"\b\d+(\.\d+)?\s?(ml|mL|g|kg|l|L|oz|lb|ppm|%)\b(\s?(/|per)\s?\w+)?", r["answer"]), r["answer"]


def test_chemical_text_carries_safety_note(bot):
    r = bot.answer("How do I treat tomato early blight?")
    assert r["grounded"] and any("local agricultural extension" in n for n in r["notes"])


def test_knowledge_base_contains_no_dosage_style_numbers(kb):
    """Guards the 'no invented dosages' rule at the source: no document may contain application rates."""
    pattern = re.compile(r"\b\d+(\.\d+)?\s?(ml|mL|kg|ppm|oz|lb)\b|per (acre|hectare|litre|liter|gallon)", re.I)
    offenders = [k for k, d in kb.docs.items() for t in d["sections"].values() if pattern.search(t)]
    assert not offenders, offenders


def test_unknown_context_label_is_ignored_safely(bot):
    r = bot.answer("What are the symptoms?", context_label="Banana___Black_sigatoka")
    assert r["grounded"] is False


def test_described_symptoms_without_crop_are_labelled_as_text_match_not_diagnosis(bot):
    r = bot.answer("white powdery coating on leaves")
    assert r["grounded"] and r["sources"][0]["matched_by"] == "symptom-similarity"
    assert any("not a diagnosis" in n for n in r["notes"])


@pytest.mark.parametrize("q", ["What are the symptoms?", "How should I water my plants?", "what fertilizer should I use"])
def test_generic_unanchored_questions_do_not_return_arbitrary_diseases(bot, q):
    assert bot.answer(q)["grounded"] is False


def test_api_chatbot_validation(client):
    assert client.post("/api/chatbot/ask", json={}).status_code == 400
    assert client.post("/api/chatbot/ask", json={"question": "   "}).status_code == 400
    assert client.post("/api/chatbot/ask", json={"question": "x" * 501}).status_code == 400
    assert client.post("/api/chatbot/ask", data="not json", content_type="text/plain").status_code == 400
    r = client.post("/api/chatbot/ask", json={"question": "Symptoms of apple cedar rust?"})
    assert r.status_code == 200 and r.get_json()["data"]["grounded"] is True


def test_api_chatbot_fallback(client):
    d = client.post("/api/chatbot/ask", json={"question": "Who is the president of Mars?"}).get_json()["data"]
    assert d["grounded"] is False and d["answer_type"] == "fallback"


def test_gru_is_loaded_by_the_api_and_reports_synthetic_training_data(client):
    d = client.get("/api/chatbot/info").get_json()["data"]
    assert d["rnn_intent_model"]["loaded"] is True
    assert "SYNTHETIC" in d["rnn_intent_model"]["training_data"] and "not used" in d["kcc_dataset"]
    assert client.get("/api/health").get_json()["data"]["chatbot_rnn_loaded"] is True


def test_understanding_metadata_is_reported(client):
    d = client.post("/api/chatbot/ask", json={"question": "How can I prevent powdery mildew on cherry?"}).get_json()["data"]
    assert d["understanding"]["intent"] == "Prevention" and d["understanding"]["method"] in ("keyword", "gru")
    assert "gru" in d["understanding"]


@pytest.mark.skipif(not INTENT_CKPT.is_file(), reason="GRU intent checkpoint not trained yet")
def test_gru_off_topic_rejection_does_not_block_legitimate_questions(kb):
    from ml.chatbot.intent_model import IntentModel
    bot = ChatbotService(kb, IntentModel.load(INTENT_CKPT))
    for q in ["Tell me about the football world cup", "what is the speed of light", "recommend me a good movie"]:
        assert bot.answer(q)["grounded"] is False
    for q in ["What causes tomato early blight?", "Is grape black rot contagious?", "Symptoms of apple cedar rust"]:
        assert bot.answer(q)["grounded"] is True, q


# --- reliability: undocumented topics must fall back, never return the closest-looking entry -------------------
@pytest.mark.parametrize("q", ["What causes apple scab?", "What causes apple black rot?",
                               "Is it safe to eat infected tomatoes?"])
def test_undocumented_topics_fall_back_instead_of_returning_another_disease(bot, q):
    r = bot.answer(q)
    assert r["answer_type"] == "fallback" and r["grounded"] is False and r["sources"] == []


def test_disease_named_for_the_wrong_crop_is_not_substituted(bot):
    r = bot.answer("What causes apple black rot?")  # black rot is documented for grape, not apple
    assert r["grounded"] is False and "Grape" not in r["answer"] and "will not substitute" in r["answer"]


@pytest.mark.parametrize("q", ["What diseases can you detect?", "Which crops do you cover?"])
def test_coverage_questions_list_the_36_classes_from_the_knowledge_base(bot, q, kb):
    r = bot.answer(q)
    assert r["grounded"] is True and r["answer_type"] == "knowledge_base"
    assert "Cedar Apple Rust" in r["answer"] and "Late Blight" in r["answer"]
    assert "None detected" not in r["answer"]
    assert {s["document"].split("knowledge_base/")[1] for s in r["sources"]} == set(kb.docs)


def test_pure_dosage_question_gets_an_explicit_refusal(bot):
    r = bot.answer("how many ml of pesticide per acre")
    assert r["grounded"] is False and "cannot provide chemical dosages" in r["answer"]
    assert not re.search(r"\d+\s*(ml|g|kg|l|litre|liter)\b", r["answer"])


def test_documented_questions_still_answered_after_the_coverage_check(bot):
    for q, doc in [("What are the symptoms of tomato late blight?", "tomato/late_blight"),
                   ("Can grape black rot spread to other plants?", "grape/black_rot"),
                   ("How can I prevent powdery mildew on cherry?", "cherry")]:
        r = bot.answer(q)
        assert r["grounded"] is True and doc in r["sources"][0]["document"]
