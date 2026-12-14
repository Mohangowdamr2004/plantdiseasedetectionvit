"""
knowledge_base.py
-----------------
Read-only loader + TF-IDF index over the project's curated agricultural knowledge base
(legacy_flask_app/knowledge_base/<crop>/<disease>.md, preserved unchanged).

Provenance note: these Markdown files are project-authored reference text. They do not carry
literature citations, so answers are "grounded in the project knowledge base", not in peer-reviewed
sources. The API labels every answer accordingly (source_type = "knowledge_base").
"""

import logging
import math
import re
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)

# Every class the classifiers can output -> its knowledge-base document (36 classes).
LABEL_TO_DOC = {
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

_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were", "be", "been",
    "this", "that", "these", "those", "it", "its", "as", "at", "by", "with", "from", "into", "than", "then",
    "so", "not", "no", "can", "may", "will", "would", "should", "could", "if", "but", "also", "such", "which",
    "what", "how", "do", "does", "did", "i", "you", "your", "my", "me", "we", "our", "about", "tell", "please",
}
_TOKEN = re.compile(r"[a-z]+")


def tokenize(text):
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 2 and t not in _STOP]


class Chunk:
    __slots__ = ("doc_key", "plant", "section", "text")

    def __init__(self, doc_key, plant, section, text):
        self.doc_key, self.plant, self.section, self.text = doc_key, plant, section, text


class KnowledgeBase:
    def __init__(self, kb_dir):
        self.kb_dir = Path(kb_dir)
        self.docs = {}       # doc_key -> {"plant": str, "disease": str, "title": str, "sections": {name: text}}
        self.chunks = []
        self._load()
        self._index()

    # ---- loading ------------------------------------------------------------
    def _load(self):
        if not self.kb_dir.is_dir():
            logger.warning("knowledge base dir not found: %s", self.kb_dir)
            return
        for f in sorted(self.kb_dir.glob("*/*.md")):
            doc_key = f"{f.parent.name}/{f.name}"
            sections, cur, buf = {}, None, []
            for line in f.read_text(encoding="utf-8").splitlines():
                m = re.match(r"^##\s+(.+)$", line)
                if m:
                    if cur is not None:
                        sections[cur] = "\n".join(buf).strip()
                    cur, buf = m.group(1).strip(), []
                elif line.startswith("# "):
                    continue
                else:
                    buf.append(line)
            if cur is not None:
                sections[cur] = "\n".join(buf).strip()
            plant = sections.get("Plant", f.parent.name.title()).strip()
            disease = sections.get("Disease", f.stem.replace("_", " ").title()).strip()
            self.docs[doc_key] = {"plant": plant, "disease": disease, "title": f"{plant} — {disease}",
                                  "crop": f.parent.name, "sections": sections}
            for name, text in sections.items():
                if name not in ("Plant", "Disease") and text.strip():
                    self.chunks.append(Chunk(doc_key, f.parent.name, name, text))
        logger.info("knowledge base: %d documents, %d chunks", len(self.docs), len(self.chunks))

    # ---- TF-IDF -------------------------------------------------------------
    def _index(self):
        toks = [tokenize(f"{c.section} {self.docs[c.doc_key]['title']} {c.text}") for c in self.chunks]
        self.token_sets = [set(t) for t in toks]
        df = Counter()
        for t in toks:
            df.update(set(t))
        n = max(len(toks), 1)
        self.idf = {w: math.log((1 + n) / (1 + d)) + 1 for w, d in df.items()}
        self.vecs = []
        for t in toks:
            tf = Counter(t)
            v = {w: c * self.idf[w] for w, c in tf.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self.vecs.append({w: x / norm for w, x in v.items()})

    def _qvec(self, query):
        tf = Counter(w for w in tokenize(query) if w in self.idf)
        v = {w: c * self.idf[w] for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 0.0
        return {w: x / norm for w, x in v.items()} if norm else {}

    def search(self, query, doc_keys=None, top_k=4):
        """Returns [(cosine_score, Chunk)] best first, restricted to doc_keys if given."""
        q = self._qvec(query)
        if not q:
            return []
        scored = []
        for chunk, vec in zip(self.chunks, self.vecs):
            if doc_keys is not None and chunk.doc_key not in doc_keys:
                continue
            s = sum(w * vec.get(t, 0.0) for t, w in q.items())
            if s > 0:
                scored.append((s, chunk))
        scored.sort(key=lambda p: -p[0])
        return scored[:top_k]

    # ---- accessors ----------------------------------------------------------
    def doc_for_label(self, raw_label):
        key = LABEL_TO_DOC.get(raw_label)
        return key if key in self.docs else None

    def section(self, doc_key, name):
        return self.docs.get(doc_key, {}).get("sections", {}).get(name, "").strip()

    def crops(self):
        return sorted({d["crop"] for d in self.docs.values()})

    def docs_for_crop(self, crop):
        return [k for k, d in self.docs.items() if d["crop"] == crop]
