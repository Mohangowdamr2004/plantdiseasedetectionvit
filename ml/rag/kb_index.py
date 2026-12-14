"""
kb_index.py
-----------
Builds the local TEXT index of the preserved agricultural knowledge base (legacy_flask_app/knowledge_base/, 36 documents) and retrieves from it.
Retrieval is embedding based (bge-small, local) and returns VERBATIM passages with their document and section: nothing is generated.

    python -m ml.rag.kb_index [--store backend/rag_store]
"""

import argparse

from backend.services.knowledge_base import LABEL_TO_DOC, KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.rag.text_embedder import DIM, TextEmbedder
from ml.rag.vector_store import VectorStore

KB_DIR = PROJECT_ROOT / "legacy_flask_app" / "knowledge_base"
COLLECTION = "kb_text"
DOC_TO_LABEL = {v: k for k, v in LABEL_TO_DOC.items()}


def chunk_records(kb):
    """One record per (document, section) passage, plus the text that is embedded for it."""
    recs = []
    for c in kb.chunks:
        d = kb.docs[c.doc_key]
        recs.append({"document": f"legacy_flask_app/knowledge_base/{c.doc_key}", "doc_key": c.doc_key, "section": c.section, "text": c.text,
                     "raw_label": DOC_TO_LABEL.get(c.doc_key), "crop": d["crop"], "plant": d["plant"], "disease": d["disease"],
                     "embed_text": f"{d['plant']} - {d['disease']}. {c.section}: {c.text}"})
    return recs


def build(store, embedder=None, kb=None):
    kb = kb or KnowledgeBase(KB_DIR)
    embedder = embedder or TextEmbedder()
    recs = chunk_records(kb)
    store.recreate(COLLECTION, DIM)
    store.upsert(COLLECTION, embedder.embed_documents([r["embed_text"] for r in recs]), [{k: v for k, v in r.items() if k != "embed_text"} for r in recs])
    return len(recs)


class TextRetriever:
    def __init__(self, store, embedder):
        self.store, self.embedder = store, embedder

    def search(self, query, limit=5, raw_label=None, crop=None):
        where = {}
        if raw_label:
            where["raw_label"] = raw_label
        if crop:
            where["crop"] = crop
        return self.store.search(COLLECTION, self.embedder.embed_query(query), limit=limit, where=where or None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=str(PROJECT_ROOT / "backend" / "rag_store"))
    args = ap.parse_args()
    store = VectorStore(args.store)
    n = build(store)
    print(f"indexed {n} knowledge-base passages into {args.store}")
    store.close()


if __name__ == "__main__":
    main()
