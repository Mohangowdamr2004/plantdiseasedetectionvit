"""
evaluate_text_retrieval.py -- measures knowledge-base retrieval relevance (local embeddings + local vector DB vs the existing lexical TF-IDF retriever).

Query set A  "name queries"      36 classes x 5 aspects = 180 queries "<plant> <disease> <aspect>"; relevant = a passage of the right document
                                 (doc hit) and of the right section (section hit).
Query set B  "symptom queries"   25 natural-language symptom descriptions WITHOUT the disease name, written by the project author from general plant-pathology
                                 knowledge (NOT taken from the knowledge-base text); relevant = a passage of the intended document. Small, subjective ground truth:
                                 reported separately and not over-interpreted.
Metrics: document Recall@1 / Recall@3 / MRR (first relevant passage rank), section hit@1 (set A).

    python -m ml.rag.evaluate_text_retrieval      -> ml/reports/rag/text_retrieval.json
"""

import json
import shutil
import tempfile

import numpy as np

from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.rag import kb_index
from ml.rag.text_embedder import TextEmbedder
from ml.rag.vector_store import VectorStore

ASPECTS = {"symptoms": "Symptoms", "causes": "Causes", "treatment": "Treatment", "prevention": "Prevention", "crop management": "Crop Management"}
SYMPTOM_QUERIES = [
    ("tomato leaves with dark water-soaked blotches and white fuzzy mold underneath", "Tomato___Late_blight"),
    ("small dark ringed spots like a target on the lower tomato leaves", "Tomato___Early_blight"),
    ("yellow upward-curling tomato leaves with stunted growth", "Tomato___Tomato_Yellow_Leaf_Curl_Virus"),
    ("mottled light and dark green mosaic pattern on tomato leaves", "Tomato___Tomato_mosaic_virus"),
    ("tiny stippling and fine webbing on tomato leaves", "Tomato___Spider_mites Two-spotted_spider_mite"),
    ("orange pustules on corn leaves", "Corn_(maize)___Common_rust_"),
    ("long cigar-shaped grey-tan lesions on corn leaves", "Corn_(maize)___Northern_Leaf_Blight"),
    ("rectangular tan lesions between the veins of corn leaves", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"),
    ("bright orange-yellow spots with red borders on apple leaves", "Apple___Cedar_apple_rust"),
    ("white powdery coating on cherry leaves", "Cherry_(including_sour)___Powdery_mildew"),
    ("white powdery coating on squash leaves", "Squash___Powdery_mildew"),
    ("black rot lesions with tiny black dots on grape leaves", "Grape___Black_rot"),
    ("tiger-stripe discoloration between the veins of grape leaves", "Grape___Esca_(Black_Measles)"),
    ("angular brown spots with a yellow halo on bell pepper leaves", "Pepper,_bell___Bacterial_spot"),
    ("blotchy asymmetric yellow mottling on citrus leaves", "Orange___Haunglongbing_(Citrus_greening)"),
    ("scorched purple-brown leaf edges on strawberry", "Strawberry___Leaf_scorch"),
    ("small brown spots with grey centres and black specks on tomato leaves", "Tomato___Septoria_leaf_spot"),
    ("yellow patches on the upper side of tomato leaves with olive-green velvety growth below", "Tomato___Leaf_Mold"),
    ("irregular dark brown lesions with concentric rings on potato leaves", "Potato___Early_blight"),
    ("large water-soaked lesions on potato leaves with white growth on the underside", "Potato___Late_blight"),
    ("small dark water-soaked spots turning into shot holes on peach leaves", "Peach___Bacterial_spot"),
    ("brown angular leaf spots on grape leaves", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"),
    ("brown concentric spots on tomato leaves and fruit", "Tomato___Target_Spot"),
    ("tomato bacterial spot small dark raised spots on leaves and fruit", "Tomato___Bacterial_spot"),
    ("yellow-orange spots on apple leaves with small black dots in the centre", "Apple___Cedar_apple_rust"),
]


def metrics(ranked_lists, relevant):
    r1 = np.mean([rel(rl[0]) for rl, rel in zip(ranked_lists, relevant)])
    r3 = np.mean([any(rel(x) for x in rl[:3]) for rl, rel in zip(ranked_lists, relevant)])
    mrr = np.mean([next((1.0 / (i + 1) for i, x in enumerate(rl) if rel(x)), 0.0) for rl, rel in zip(ranked_lists, relevant)])
    return {"recall_at_1": float(r1), "recall_at_3": float(r3), "mrr": float(mrr), "n": len(ranked_lists)}


def main():
    kb = KnowledgeBase(kb_index.KB_DIR)
    d = tempfile.mkdtemp()
    store = VectorStore(d)
    emb = TextEmbedder()
    n = kb_index.build(store, emb, kb)
    ret = kb_index.TextRetriever(store, emb)
    classes = json.load(open(PROJECT_ROOT / "ml/data/class_mapping.json", encoding="utf-8"))["classes"]
    from backend.services.knowledge_base import LABEL_TO_DOC
    out = {"n_passages": n, "text_model": "BAAI/bge-small-en-v1.5", "vector_db": "Qdrant (embedded local mode)"}
    for label, search in (("embedding_retrieval", lambda q: [(r["payload"]["raw_label"], r["payload"]["section"]) for r in ret.search(q, 10)]),
                          ("tfidf_baseline", lambda q: [(kb_index.DOC_TO_LABEL.get(c.doc_key), c.section) for _, c in kb.search(q, top_k=10)])):
        ranked, rel_doc, rel_sec = [], [], []
        for raw in classes:
            doc = kb.docs[LABEL_TO_DOC[raw]]
            for asp, section in ASPECTS.items():
                ranked.append(search(f"{doc['plant']} {doc['disease']} {asp}"))
                rel_doc.append(lambda x, raw=raw: x[0] == raw)
                rel_sec.append(lambda x, raw=raw, section=section: x[0] == raw and x[1] == section)
        a_doc, a_sec = metrics(ranked, rel_doc), metrics(ranked, rel_sec)
        sy_ranked = [search(q) for q, _ in SYMPTOM_QUERIES]
        b = metrics(sy_ranked, [lambda x, raw=raw: x[0] == raw for _, raw in SYMPTOM_QUERIES])
        out[label] = {"A_name_queries_document": a_doc, "A_name_queries_document_and_section": a_sec, "B_symptom_queries_document": b}
    out["note"] = "Set B ground truth is the author's reading of general plant pathology, n=25: indicative only."
    store.close()
    shutil.rmtree(d, ignore_errors=True)
    p = PROJECT_ROOT / "ml" / "reports" / "rag"
    p.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p / "text_retrieval.json", "w", encoding="utf-8"), indent=2)
    for k in ("embedding_retrieval", "tfidf_baseline"):
        v = out[k]
        print(f"{k:20s} A doc R@1 {v['A_name_queries_document']['recall_at_1']:.3f} R@3 {v['A_name_queries_document']['recall_at_3']:.3f} | A doc+section R@1 "
              f"{v['A_name_queries_document_and_section']['recall_at_1']:.3f} | B R@1 {v['B_symptom_queries_document']['recall_at_1']:.3f} R@3 {v['B_symptom_queries_document']['recall_at_3']:.3f} MRR {v['B_symptom_queries_document']['mrr']:.3f}")


if __name__ == "__main__":
    main()
