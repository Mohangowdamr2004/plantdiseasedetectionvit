"""
answerability_signals.py -- which signal separates "the KB can answer this question about the named disease" from "the KB has no such information"?
DEVELOPMENT sets only (main, H1, H2, H3, H4 are all development now): positives = in-scope questions (expected document known), negatives = missing-information questions about a covered disease
(H3 n1-n6, H4 m1-m12). Signals per question, computed against the named disease's own document(s):
  lex_missing_share   share of the question's specific words (crop / intent words and the disease name removed) that do not occur in the disease documents
  emb_max_sim         maximum cosine similarity (local BAAI/bge-small-en-v1.5) between the question and any section of the disease documents (no 'Distinguishing Features')
Reports AUROC and, for each signal, the operating point that keeps >= 97 % of the in-scope questions and how many missing-information questions it catches.
    python -m ml.rag.eval.answerability_signals
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from backend.services.chatbot_service import ChatbotService
from backend.services.knowledge_base import KnowledgeBase, tokenize
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.rag.text_embedder import TextEmbedder

E = PROJECT_ROOT / "ml" / "rag" / "eval"
SETS = ["rag_eval_set.jsonl", "rag_heldout_set.jsonl", "rag_heldout_h2_set.jsonl", "rag_heldout_h3_set.jsonl", "rag_heldout_h4_set.jsonl"]


def main():
    kb = KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
    bot = ChatbotService(kb, None, None)
    emb = TextEmbedder("cpu")
    sect_vec = {}
    for k, d in kb.docs.items():
        names = [n for n in d["sections"] if n not in ("Distinguishing Features", "Plant", "Disease")]
        v = emb.embed_documents([d["sections"][n] for n in names])
        sect_vec[k] = (names, v)
    rows = []
    for fn in SETS:
        for line in open(E / fn, encoding="utf-8"):
            it = json.loads(line)
            q = " ".join(it["question"].lower().split())
            q, _ = bot._correct_spelling(q)
            if it["type"] == "in_scope":
                label, doc = 1, it["expected_doc"]
            elif it.get("kind") == "missing_info":
                label, doc = 0, it["doc"]
            elif fn == "rag_heldout_h3_set.jsonl" and it["id"] in {f"h3_n{i}" for i in range(1, 7)}:
                hits = bot._detect_docs(q)
                if not hits:
                    continue
                label, doc = 0, max(hits, key=hits.get)
            else:
                continue
            hits = bot._detect_docs(q)
            if doc not in hits and not hits:
                continue
            scope = [doc]
            name_tokens = {t for ph in bot._matched_phrases(q, hits) for t in tokenize(ph)}
            r = bot._residual_missing(q, scope, name_tokens)
            share = (len(r[0]) / r[1]) if r else 0.0
            names, V = sect_vec[doc]
            sim = float((V @ emb.embed_query(q)).max())
            rows.append((label, share, sim, it["id"], q, (r[1] if r else 0)))
    y = np.array([r[0] for r in rows])
    print(f"n={len(y)} (in-scope {int(y.sum())}, missing-information {int((1 - y).sum())})")
    for name, idx, higher_is_answerable in (("lex_missing_share", 1, False), ("emb_max_sim", 2, True)):
        s = np.array([r[idx] for r in rows])
        score = s if higher_is_answerable else -s
        auc = roc_auc_score(y, score)
        pos = np.sort(score[y == 1])
        thr = pos[int(np.floor(0.03 * len(pos)))]          # keeps ~97 % of the in-scope questions
        caught = float((score[y == 0] < thr).mean())
        kept = float((score[y == 1] >= thr).mean())
        print(f"  {name}: AUROC {auc:.3f}; threshold {(thr if higher_is_answerable else -thr):.3f} keeps {100 * kept:.0f}% of in-scope and catches {100 * caught:.0f}% of the missing-information questions")
        print("     in-scope median", round(float(np.median(s[y == 1])), 3), "| missing median", round(float(np.median(s[y == 0])), 3))
    json.dump([{"label": r[0], "lex_missing_share": r[1], "emb_max_sim": r[2], "id": r[3], "question": r[4]} for r in rows], open(PROJECT_ROOT / "ml/reports/rag/v4/answerability_signals_dev.json", "w"), indent=1)


if __name__ == "__main__":
    main()
