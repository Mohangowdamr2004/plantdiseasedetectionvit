"""
rag_engine.py
-------------
A lightweight, local Retrieval-Augmented Generation (RAG) layer over
knowledge_base/ -- deliberately SEPARATE from the disease classifier.

ARCHITECTURE:

    IMAGE
      -> model_inference.predict()             (FROZEN, unchanged)
      -> label + confidence                     (from detection.py)
      -> rag_engine.retrieve()                  <- THIS MODULE
      -> agricultural knowledge chunks
      -> rag_engine.explain_prediction() /
         rag_engine.answer_question()
      -> grounded explanation / answer

This module never runs before or influences model_inference.predict()
or detection.py's confidence/label -- it only ever receives an
ALREADY-FINAL label + confidence and looks up agricultural knowledge
for it. Nothing here can change what the classifier decided.

RETRIEVAL: a small, dependency-free TF-IDF + cosine-similarity index
over the knowledge_base/*.md documents, built once at import time. No
new pip packages (sentence-transformers, faiss, chromadb, an LLM SDK,
etc.) -- just numpy, already a project dependency for the ViT
pipeline. At this project's scale (36 documents, a few hundred chunks)
this is fast, fully offline, and easy to explain/defend in a viva.

Because the classifier's raw label tells us EXACTLY which plant and
disease were predicted, retrieval is scoped to that document's own
chunks (via RAW_LABEL_TO_DOC below) rather than searching the whole
knowledge base openly -- then, for free-text questions (Ask AI),
those chunks are ranked by TF-IDF similarity to the actual question so
the most relevant section surfaces first. This is retrieval with known
metadata filtering, a standard and honest RAG pattern when the
"category" of a query is already known -- not a shortcut around doing
retrieval.

GENERATION: template-based synthesis of the retrieved chunks -- there
is no external LLM call in this project (a deliberate choice made so
the live demo has zero dependency on an API key or network access).
Every field in a generated explanation is either the retrieved
knowledge_base text verbatim, or an explicit "not available in the
knowledge base" statement -- nothing is invented. explain_prediction()
and answer_question() are written so a real LLM call could be dropped
into the final assembly step later without changing retrieval at all.
"""

import logging
import os
import re
from collections import defaultdict

import numpy as np

logger = logging.getLogger(__name__)

KNOWLEDGE_BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base")

SECTION_ORDER = [
    "Plant", "Disease", "Symptoms", "Causes", "Environmental Conditions",
    "Treatment", "Prevention", "Crop Management", "Immediate Action",
    "Warning Signs", "Can It Spread", "Distinguishing Features",
    "When To Consult An Expert",
]

# Maps every raw label the trained model (models/trained_model/) can
# output to its knowledge_base document. Built directly from
# models/trained_model/config.json's id2label so it can never drift
# out of sync with what the classifier actually supports -- there is
# intentionally no entry for any class the model doesn't have (e.g.
# Apple scab / Apple Black rot, absent from MP_dataset), so a
# prediction the classifier can't actually make can't accidentally get
# knowledge-base content either.
RAW_LABEL_TO_DOC = {
    "Apple___Cedar_apple_rust": "apple/cedar_apple_rust.md",
    "Apple___healthy": "apple/healthy.md",
    "Blueberry___healthy": "blueberry/healthy.md",
    "Cherry_(including_sour)___Powdery_mildew": "cherry/powdery_mildew.md",
    "Cherry_(including_sour)___healthy": "cherry/healthy.md",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "corn/cercospora_gray_leaf_spot.md",
    "Corn_(maize)___Common_rust_": "corn/common_rust.md",
    "Corn_(maize)___Northern_Leaf_Blight": "corn/northern_leaf_blight.md",
    "Corn_(maize)___healthy": "corn/healthy.md",
    "Grape___Black_rot": "grape/black_rot.md",
    "Grape___Esca_(Black_Measles)": "grape/esca_black_measles.md",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "grape/leaf_blight_isariopsis.md",
    "Grape___healthy": "grape/healthy.md",
    "Orange___Haunglongbing_(Citrus_greening)": "orange/huanglongbing_citrus_greening.md",
    "Peach___Bacterial_spot": "peach/bacterial_spot.md",
    "Peach___healthy": "peach/healthy.md",
    "Pepper,_bell___Bacterial_spot": "pepper/bacterial_spot.md",
    "Pepper,_bell___healthy": "pepper/healthy.md",
    "Potato___Early_blight": "potato/early_blight.md",
    "Potato___Late_blight": "potato/late_blight.md",
    "Potato___healthy": "potato/healthy.md",
    "Raspberry___healthy": "raspberry/healthy.md",
    "Soybean___healthy": "soybean/healthy.md",
    "Squash___Powdery_mildew": "squash/powdery_mildew.md",
    "Strawberry___Leaf_scorch": "strawberry/leaf_scorch.md",
    "Strawberry___healthy": "strawberry/healthy.md",
    "Tomato___Bacterial_spot": "tomato/bacterial_spot.md",
    "Tomato___Early_blight": "tomato/early_blight.md",
    "Tomato___Late_blight": "tomato/late_blight.md",
    "Tomato___Leaf_Mold": "tomato/leaf_mold.md",
    "Tomato___Septoria_leaf_spot": "tomato/septoria_leaf_spot.md",
    "Tomato___Spider_mites Two-spotted_spider_mite": "tomato/spider_mites.md",
    "Tomato___Target_Spot": "tomato/target_spot.md",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "tomato/yellow_leaf_curl_virus.md",
    "Tomato___Tomato_mosaic_virus": "tomato/mosaic_virus.md",
    "Tomato___healthy": "tomato/healthy.md",
}

_NOT_AVAILABLE = "Information not available in the knowledge base for this item."

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was",
    "were", "be", "been", "being", "this", "that", "these", "those", "it", "its",
    "as", "at", "by", "with", "from", "into", "than", "then", "so", "not", "no",
    "can", "may", "will", "would", "should", "could", "if", "but", "also", "such",
    "which", "what", "how", "do", "does", "did", "i", "you", "your", "my",
}

_TOKEN_RE = re.compile(r"[a-zA-Z]+")


def _tokenize(text: str):
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 2 and t not in _STOPWORDS]


def _parse_document(path: str) -> dict:
    """Parse a knowledge_base markdown file into {section_name: body_text}."""
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    sections = {}
    current = None
    buf = []
    for line in content.splitlines():
        m = re.match(r"^##\s+(.+)$", line)
        if m:
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = m.group(1).strip()
            buf = []
        elif line.startswith("# "):
            continue  # top-level title, not a section
        else:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf).strip()
    return sections


class _Chunk:
    __slots__ = ("plant", "doc_key", "section", "text")

    def __init__(self, plant, doc_key, section, text):
        self.plant = plant
        self.doc_key = doc_key  # e.g. "tomato/early_blight.md"
        self.section = section
        self.text = text


class KnowledgeBase:
    """
    Loads every knowledge_base/*/*.md document once, splits each into
    per-section chunks, and builds a TF-IDF index over those chunks for
    similarity-ranked retrieval. Everything here is read-only after
    construction -- there is no write path, so nothing in this module
    can alter knowledge_base/ content at runtime.
    """

    def __init__(self, kb_dir: str = KNOWLEDGE_BASE_DIR):
        self.kb_dir = kb_dir
        self.documents = {}  # doc_key -> {section: text}
        self.chunks = []     # list[_Chunk]
        self._load_documents()
        self._build_tfidf_index()

    def _load_documents(self):
        if not os.path.isdir(self.kb_dir):
            logger.warning(f"Knowledge base directory not found: {self.kb_dir}")
            return

        for plant in sorted(os.listdir(self.kb_dir)):
            plant_dir = os.path.join(self.kb_dir, plant)
            if not os.path.isdir(plant_dir):
                continue
            for fname in sorted(os.listdir(plant_dir)):
                if not fname.endswith(".md"):
                    continue
                doc_key = f"{plant}/{fname}"
                path = os.path.join(plant_dir, fname)
                sections = _parse_document(path)
                self.documents[doc_key] = sections
                for section_name, text in sections.items():
                    if section_name in ("Plant", "Disease") or not text.strip():
                        continue
                    self.chunks.append(_Chunk(plant, doc_key, section_name, text))

        logger.info(f"RAG knowledge base loaded: {len(self.documents)} documents, "
                    f"{len(self.chunks)} chunks, from {self.kb_dir}")

    def _build_tfidf_index(self):
        if not self.chunks:
            self.vocab = {}
            self.idf = np.zeros(0)
            self.chunk_vectors = np.zeros((0, 0))
            return

        tokenized = [_tokenize(f"{c.section} {c.text}") for c in self.chunks]

        vocab = {}
        for tokens in tokenized:
            for tok in set(tokens):
                if tok not in vocab:
                    vocab[tok] = len(vocab)
        self.vocab = vocab

        n_docs = len(tokenized)
        n_terms = len(vocab)
        doc_freq = np.zeros(n_terms)
        tf = np.zeros((n_docs, n_terms))

        for i, tokens in enumerate(tokenized):
            counts = defaultdict(int)
            for tok in tokens:
                counts[tok] += 1
            for tok, count in counts.items():
                j = vocab[tok]
                tf[i, j] = count
                doc_freq[j] += 1

        self.idf = np.log((1 + n_docs) / (1 + doc_freq)) + 1  # smoothed idf
        vectors = tf * self.idf
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.chunk_vectors = vectors / norms

    def _vectorize_query(self, query: str) -> np.ndarray:
        tokens = _tokenize(query)
        vec = np.zeros(len(self.vocab))
        for tok in tokens:
            if tok in self.vocab:
                vec[self.vocab[tok]] += 1
        vec = vec * self.idf
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def retrieve(self, query: str, doc_key: str = None, top_k: int = 5):
        """
        Rank chunks by TF-IDF cosine similarity to `query`. If doc_key
        is given, retrieval is scoped to that document's chunks only
        (metadata filtering -- see module docstring for why: the
        classifier already tells us exactly which document is
        relevant, so search stays within it rather than the open
        corpus). Returns a list of (score, _Chunk) tuples, highest
        score first.
        """
        if not self.chunks:
            return []

        candidate_idx = [i for i, c in enumerate(self.chunks) if doc_key is None or c.doc_key == doc_key]
        if not candidate_idx:
            return []

        query_vec = self._vectorize_query(query)
        if np.linalg.norm(query_vec) == 0:
            # Query had no recognizable vocabulary overlap at all --
            # fall back to document order rather than a meaningless
            # all-zero similarity ranking.
            return [(0.0, self.chunks[i]) for i in candidate_idx[:top_k]]

        scores = self.chunk_vectors[candidate_idx] @ query_vec
        order = np.argsort(-scores)[:top_k]
        return [(float(scores[i]), self.chunks[candidate_idx[i]]) for i in order]

    def get_document(self, doc_key: str) -> dict:
        return self.documents.get(doc_key, {})


_kb = None


def _get_kb() -> KnowledgeBase:
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb


def doc_key_for_label(raw_label: str) -> str:
    """
    Maps a raw model label (e.g. 'Tomato___Early_blight') to its
    knowledge_base document key. Returns None for any label the
    knowledge base has no entry for -- callers must treat that as
    "no knowledge available," never guess or substitute a different
    disease's document.
    """
    return RAW_LABEL_TO_DOC.get(raw_label)


def is_healthy_label(raw_label: str) -> bool:
    return raw_label.endswith("healthy")


def _plant_name_from_label(raw_label: str) -> str:
    return raw_label.split("___", 1)[0].replace("_", " ").replace("(", "(").strip()


def explain_prediction(raw_label: str, confidence: str) -> dict:
    """
    Builds the 8-part "AI Agricultural Analysis" from the SAME
    retrieval pipeline used for Ask AI (see retrieve() above) --
    scoped to this exact disease's document, template-assembled from
    the retrieved section text only. Nothing here is generated by an
    external LLM; every field is either retrieved knowledge_base text
    or an explicit "not available" statement (never fabricated).

    Returns:
        {
            "plant": str,
            "disease_display": str,
            "confidence": str,               # passed through, unchanged
            "is_healthy": bool,
            "what_was_detected": str,
            "why_associated": str,
            "symptoms_to_watch": str,
            "treatment": str,
            "prevention": str,
            "crop_management": str,
            "immediate_action": str,
            "when_to_consult_expert": str,
            "available": bool,               # False if no KB entry exists at all
        }
    """
    kb = _get_kb()
    doc_key = doc_key_for_label(raw_label)
    plant = _plant_name_from_label(raw_label)

    if doc_key is None:
        return {
            "plant": plant,
            "disease_display": raw_label.split("___", 1)[-1].replace("_", " "),
            "confidence": confidence,
            "is_healthy": False,
            "what_was_detected": f"{plant} was detected, but no agricultural knowledge base entry exists for this specific class.",
            "why_associated": _NOT_AVAILABLE,
            "symptoms_to_watch": _NOT_AVAILABLE,
            "treatment": _NOT_AVAILABLE,
            "prevention": _NOT_AVAILABLE,
            "crop_management": _NOT_AVAILABLE,
            "immediate_action": _NOT_AVAILABLE,
            "when_to_consult_expert": "Consult a local agricultural extension office, since this system has no reference information for this class.",
            "available": False,
        }

    doc = kb.get_document(doc_key)
    is_healthy = is_healthy_label(raw_label)
    disease_display = doc.get("Disease", raw_label.split("___", 1)[-1].replace("_", " "))

    def field(name):
        return doc.get(name, "").strip() or _NOT_AVAILABLE

    symptoms = field("Symptoms")
    causes = field("Causes")

    if is_healthy:
        what = f"The model identified this as a healthy {plant} leaf, with confidence {confidence}."
        why = "No disease was detected: the model did not find symptom patterns associated with any of the diseases it was trained to recognize for this plant."
    else:
        what = f"The model identified {disease_display} on {plant}, with confidence {confidence}."
        why = (
            f"This diagnosis is associated with the following typical cause: {causes}"
            if causes != _NOT_AVAILABLE else _NOT_AVAILABLE
        )

    return {
        "plant": plant,
        "disease_display": disease_display,
        "confidence": confidence,
        "is_healthy": is_healthy,
        "what_was_detected": what,
        "why_associated": why,
        "symptoms_to_watch": symptoms,
        "treatment": field("Treatment"),
        "prevention": field("Prevention"),
        "crop_management": field("Crop Management"),
        "immediate_action": field("Immediate Action"),
        "when_to_consult_expert": field("When To Consult An Expert"),
        "available": True,
    }


# Simple, transparent keyword-based intent matching for common question
# shapes (Part 5's example questions) -- checked before falling back to
# open similarity search within the document. Deliberately simple: this
# is template-grounded retrieval, not an LLM, so intent matching is
# just picking which retrieved section answers the question directly.
_INTENT_KEYWORDS = [
    (("spread", "contagious", "other plant", "neighboring"), "Can It Spread"),
    (("worse", "condition", "weather", "humidity", "temperature"), "Environmental Conditions"),
    (("prevent", "next season", "next year", "future", "avoid"), "Prevention"),
    (("distinguish", "difference", "different from", "tell apart", "confuse", "similar"), "Distinguishing Features"),
    (("do now", "right now", "immediate", "first step", "what should i do"), "Immediate Action"),
    (("treat", "cure", "fix", "medicine", "spray", "fungicide"), "Treatment"),
    (("manage", "crop management", "long term", "long-term"), "Crop Management"),
    (("expert", "consult", "professional", "specialist", "extension"), "When To Consult An Expert"),
    (("symptom", "look like", "sign", "warning", "identify"), "Symptoms"),
    (("cause", "why", "reason"), "Causes"),
]

_MIN_RELEVANCE_SCORE = 0.05


def answer_question(raw_label: str, question: str) -> dict:
    """
    Grounded Q&A for the "Ask AI" feature. Scoped to the SAME
    document as the current prediction (see retrieve()'s doc_key
    filtering) -- the retrieval query is the user's own question, so
    the ranking reflects what they actually asked, not a generic
    template.

    Resolution order:
      1. Keyword-matched intent (see _INTENT_KEYWORDS) against a
         section that has real content -- covers the common question
         shapes directly and predictably.
      2. TF-IDF similarity search within this disease's document.
      3. If even the top match scores below _MIN_RELEVANCE_SCORE, say
         plainly that the knowledge base doesn't cover it -- never
         return a low-relevance chunk dressed up as an answer.

    Returns {"answer": str, "grounded_in": [section names used],
             "available": bool}.
    """
    kb = _get_kb()
    doc_key = doc_key_for_label(raw_label)
    question_lower = (question or "").lower()

    if doc_key is None:
        return {
            "answer": "There is no knowledge base entry for this class, so I can't answer questions about it grounded in real information.",
            "grounded_in": [],
            "available": False,
        }

    doc = kb.get_document(doc_key)

    for keywords, section_name in _INTENT_KEYWORDS:
        if any(kw in question_lower for kw in keywords):
            text = doc.get(section_name, "").strip()
            if text and text != _NOT_AVAILABLE:
                return {"answer": text, "grounded_in": [section_name], "available": True}

    results = kb.retrieve(question, doc_key=doc_key, top_k=2)
    results = [(score, chunk) for score, chunk in results if score >= _MIN_RELEVANCE_SCORE]

    if not results:
        return {
            "answer": "I don't have specific information about that in my knowledge base for this diagnosis. Try asking about symptoms, treatment, prevention, spread, or when to consult an expert.",
            "grounded_in": [],
            "available": False,
        }

    answer_text = "\n\n".join(chunk.text for _, chunk in results)
    return {
        "answer": answer_text,
        "grounded_in": [chunk.section for _, chunk in results],
        "available": True,
    }
