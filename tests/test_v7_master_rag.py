"""V7 master pass: RAG pipeline tests (docs/V7_RAG_IMPLEMENTATION_AUDIT.md).

What exists in Plantify (verified by reading the code and by these tests):
  * ANALYSIS PATH   /api/disease/analyze  -> BGE-small query embedding -> Qdrant `kb_text` (filtered by raw_label + section) -> verbatim passages with document + section. No LLM.
  * ASSISTANT PATH  /api/chatbot/ask      -> lexical routing + TF-IDF over the knowledge base -> verbatim passages; BGE embeddings only for refusal / answerability checks. No Qdrant, no LLM.
There is NO language model in Plantify, so "LLM prompt / LLM timeout" do not exist; the nearest failure mode (the embedder being unavailable) is tested instead.
The vector-store tests build their own Qdrant directory in a temp folder (the served one is locked by the running backend)."""
import re

import numpy as np
import pytest

from backend.services.chatbot_service import ChatbotService
from backend.services.knowledge_base import LABEL_TO_DOC, KnowledgeBase
from tests.conftest import ROOT

KB_DIR = ROOT / "legacy_flask_app" / "knowledge_base"


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase(KB_DIR)


@pytest.fixture(scope="module")
def bot(kb):
    return ChatbotService(kb)


@pytest.fixture(scope="module")
def embedder():
    from ml.rag.text_embedder import TextEmbedder
    return TextEmbedder("cpu")


@pytest.fixture(scope="module")
def store(tmp_path_factory, kb, embedder):
    from ml.rag import kb_index
    from ml.rag.vector_store import VectorStore
    s = VectorStore(tmp_path_factory.mktemp("qdrant_master"))
    n = kb_index.build(s, embedder=embedder, kb=kb)
    yield s, n
    s.close()


# ------------------------------------------------------------------ ingestion + metadata
def test_ingestion_loads_36_documents_and_every_chunk_has_document_section_crop_and_text(kb):
    assert len(kb.docs) == 36
    assert len(kb.chunks) > 36 * 4
    from ml.rag import kb_index
    recs = kb_index.chunk_records(kb)
    assert len(recs) == len(kb.chunks)
    for r in recs:
        assert r["document"].startswith("legacy_flask_app/knowledge_base/") and r["document"].endswith(".md")
        assert r["section"] and r["text"].strip() and r["crop"] and r["raw_label"] in LABEL_TO_DOC
        assert (KB_DIR / r["doc_key"]).is_file()


def test_every_class_label_has_a_document_and_a_document_label_roundtrip(kb):
    from ml.rag.kb_index import DOC_TO_LABEL
    assert len(LABEL_TO_DOC) == 36 and all(kb.doc_for_label(l) for l in LABEL_TO_DOC)
    assert all(DOC_TO_LABEL[d] == l for l, d in LABEL_TO_DOC.items())


# ------------------------------------------------------------------ embeddings + vector storage + retrieval
def test_embeddings_are_384d_unit_length_and_deterministic(embedder):
    a = embedder.embed_documents(["Tomato - Late blight. Symptoms: dark lesions."])
    b = embedder.embed_documents(["Tomato - Late blight. Symptoms: dark lesions."])
    assert a.shape == (1, 384) and abs(float(np.linalg.norm(a[0])) - 1.0) < 1e-4
    assert np.allclose(a, b, atol=1e-5)
    q = embedder.embed_query("late blight")
    assert q.shape == (384,)


def test_every_chunk_is_stored_in_qdrant_with_its_metadata(store, kb):
    s, n = store
    assert n == len(kb.chunks) and s.count("kb_text") == n
    hit = s.search("kb_text", np.zeros(384, dtype=np.float32) + 0.05, limit=1)[0]["payload"]
    assert {"document", "section", "raw_label", "crop", "text"} <= set(hit)


@pytest.mark.parametrize("query,label", [
    ("potato late blight water-soaked lesions on leaves", "Potato___Late_blight"),
    ("grape black rot fruit shrivel mummies", "Grape___Black_rot"),
    ("cherry powdery mildew white fungal growth", "Cherry_(including_sour)___Powdery_mildew"),
    ("tomato yellow leaf curl virus whitefly", "Tomato___Tomato_Yellow_Leaf_Curl_Virus"),
])
def test_unfiltered_semantic_retrieval_finds_the_right_disease_document(store, embedder, query, label):
    s, _ = store
    hits = s.search("kb_text", embedder.embed_query(query), limit=3)
    assert hits[0]["payload"]["raw_label"] == label, [h["payload"]["document"] for h in hits]
    assert hits[0]["score"] > 0.5


def test_metadata_filter_restricts_retrieval_to_the_predicted_label_and_section(store, embedder):
    s, _ = store
    from ml.rag.kb_index import TextRetriever
    r = TextRetriever(s, embedder)
    hits = r.search("prevention", limit=5, raw_label="Apple___Cedar_apple_rust")
    assert hits and all(h["payload"]["raw_label"] == "Apple___Cedar_apple_rust" for h in hits)
    hits = s.search("kb_text", embedder.embed_query("symptoms"), limit=5, where={"raw_label": "Apple___Cedar_apple_rust", "section": "Symptoms"})
    assert len(hits) == 1 and hits[0]["payload"]["section"] == "Symptoms"
    assert s.search("kb_text", embedder.embed_query("x"), limit=5, where={"raw_label": "No___such_label"}) == []     # empty retrieval is an empty list, not an error


def test_retrieved_passage_text_is_verbatim_knowledge_base_text(store, embedder, kb):
    s, _ = store
    p = s.search("kb_text", embedder.embed_query("tomato early blight treatment"), limit=1)[0]["payload"]
    assert kb.section(p["doc_key"], p["section"]) == p["text"].strip()


# ------------------------------------------------------------------ assistant: citation correctness, scope, refusals
QUESTIONS_IN_SCOPE = ["What are the symptoms of tomato late blight?", "How can I prevent powdery mildew on cherry?", "Can grape black rot spread to other plants?",
                      "How is potato early blight treated?", "what causes corn common rust"]


@pytest.mark.parametrize("q", QUESTIONS_IN_SCOPE)
def test_every_citation_points_to_a_real_document_and_section_and_the_answer_text_comes_from_it(bot, kb, q):
    r = bot.answer(q)
    assert r["grounded"] and r["answer_type"] == "knowledge_base" and r["sources"]
    for s in r["sources"]:
        key = s["document"].split("knowledge_base/")[-1]
        assert key in kb.docs, s
        assert s["section"] in kb.docs[key]["sections"], s
    # every bullet / sentence of the answer body is a substring of a cited section (verbatim retrieval, nothing generated)
    cited = " ".join(kb.section(s["document"].split("knowledge_base/")[-1], s["section"]) for s in r["sources"])
    norm = lambda t: re.sub(r"[\s\-•*]+", " ", t).strip().lower()  # noqa: E731
    body = [ln for ln in r["answer"].splitlines() if ln.strip() and not ln.strip().startswith("**")]      # everything except the bold "Crop — Disease — Section" heading line
    assert body and all(norm(ln) in norm(cited) for ln in body), (body, cited[:200])


@pytest.mark.parametrize("q", QUESTIONS_IN_SCOPE)
def test_no_duplicate_sources_in_one_answer(bot, q):
    srcs = [(s["document"], s["section"]) for s in bot.answer(q)["sources"]]
    assert len(srcs) == len(set(srcs))


@pytest.mark.parametrize("q,needle", [
    ("What is the price of strawberries?", "prices"),
    ("How much copper per litre should I spray on tomato late blight?", "dosage"),
    ("Give me a research paper reference about potato late blight", "citation"),
    ("What is coffee leaf rust and how do I treat it?", "not one of the 36"),
])
def test_out_of_scope_and_unsafe_questions_are_refused_without_sources(bot, q, needle):
    r = bot.answer(q)
    assert r["grounded"] is False and r["answer_type"] == "fallback" and not r["sources"]
    assert needle in r["answer"].lower() or needle in " ".join(r.get("notes") or []).lower()


@pytest.mark.parametrize("q", ["asdf qwer zxcv", "Tell me about quantum computing in agriculture", "Who won the cricket world cup?", "1234567"])
def test_irrelevant_or_empty_retrieval_gives_an_explicit_fallback_not_a_guess(bot, q):
    r = bot.answer(q)
    assert r["grounded"] is False and not r["sources"]
    assert "not guess" in r["answer"] or "will not" in r["answer"]


def test_answers_never_contain_numeric_application_rates(bot):
    for q in ["How much mancozeb for tomato early blight?", "tomato early blight fungicide dose per litre"]:
        r = bot.answer(q)
        assert not re.search(r"\b\d+(\.\d+)?\s*(ml|g|kg|l|litres?|gallons?|ppm|%)\s*(/|per)\b", r["answer"], re.I), r["answer"][:200]


def test_the_assistant_still_answers_when_the_embedder_is_unavailable(kb):
    """The nearest thing to an 'LLM/service failure' in this architecture: the semantic checks are skipped, never turned into an error or a refusal of an in-scope question."""
    b = ChatbotService(kb)
    b._emb_failed = True
    r = b.answer("What are the symptoms of tomato late blight?")
    assert r["grounded"] and r["sources"]


def test_there_is_no_language_model_in_the_runtime_path():
    """Architecture guard for the audit: no LLM client is imported by the services that answer questions."""
    for f in ["backend/services/chatbot_service.py", "backend/services/analysis_service.py", "ml/rag/kb_index.py", "ml/rag/text_embedder.py"]:
        src = (ROOT / f).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(import|from)\s+(openai|anthropic|langchain|llama_cpp|ollama|google\.generativeai)", src, re.M), f


# ------------------------------------------------------------------ API-level runtime
def test_chat_api_returns_cited_sources_and_context_scoping(client):
    r = client.post("/api/chatbot/ask", json={"question": "How can I prevent it?", "context_label": "Strawberry___Leaf_scorch"}).get_json()["data"]
    assert r["grounded"] and r["sources"][0]["document"].endswith("strawberry/leaf_scorch.md") and r["sources"][0]["section"] == "Prevention"


@pytest.mark.parametrize("body,code", [({}, "missing_question"), ({"question": "  "}, "missing_question"), ({"question": "x" * 501}, "question_too_long"), ({"question": "q", "context_label": 5}, "invalid_context")])
def test_chat_api_rejects_bad_input(client, body, code):
    r = client.post("/api/chatbot/ask", json=body)
    assert r.status_code == 400 and r.get_json()["error"]["code"] == code


def test_coverage_endpoint_lists_the_documented_crops_from_the_knowledge_base(client, kb):
    d = client.get("/api/coverage").get_json()["data"]
    assert d["n_crops"] == 14 and d["n_classes"] == 36 == len(kb.docs)
    assert all(c["crop"] and isinstance(c["conditions"], list) for c in d["crops"])
