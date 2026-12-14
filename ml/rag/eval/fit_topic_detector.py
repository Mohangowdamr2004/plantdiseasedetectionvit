"""
fit_topic_detector.py -- fits the SEMANTIC unsupported-topic detector of the assistant (V6).

The keyword list of ChatbotService.UNSUPPORTED_TOPICS covers only the phrasings its author thought of (a fresh set, H7, showed it catches about half). This detector compares the question
with short prototype sentences for the kinds of question a plant-disease knowledge base can never answer (money, statistics, forecasts, law, shopping, history, research news, climate
trends) using the local bge-small embedder that the assistant already uses.  Rule: refuse when s_unsupported >= T and s_unsupported - s_supported >= delta, on the question with crop and disease names masked (supported = prototype sentences of the 12 question types the
knowledge base answers).  (T, delta) are chosen on DEVELOPMENT questions only: the in-scope questions of every earlier set (evaluation set, H1-H5, typo set, H6, H7 controls and multi-intent) must NEVER be refused
(zero false refusals is a hard constraint), and subject to that as many H6 / H7 unsupported-topic questions as possible are caught. H8 (never looked at) is the final check.
Writes backend/rag_topic_detector.json.
    python -m ml.rag.eval.fit_topic_detector
"""
import json
import time

import numpy as np

from backend.services.chatbot_service import ChatbotService
from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT

OUT = PROJECT_ROOT / "backend" / "rag_topic_detector.json"
EVD = PROJECT_ROOT / "ml" / "rag" / "eval"
SUPPORTED = ["What are the symptoms of it? What does it look like?", "What causes it? Which pathogen is responsible?", "How can it be prevented or avoided?", "How is it treated, which fungicide or control measure helps?",
             "How does it spread to other plants?", "Which weather or conditions favour it?", "What should I do right away when I find it?", "How do I tell it apart from other diseases?",
             "When should I consult an expert?", "How do I manage and monitor it in the field over time?", "How serious is it, what are the warning signs?", "What does a healthy plant look like?"]
PROTOTYPES = {
    "economics": ["What does it cost, how much money is involved, what is the price or the budget?", "How much income, profit or financial loss do farmers have?",
                  "Are there subsidies, compensation, insurance or loans for farmers?", "How expensive is the equipment, the replacement or the service?"],
    "statistics": ["How many hectares, farms, people or countries are affected? Give me the figures and statistics.", "How common or widespread is it, and what is the number of outbreaks?",
                   "What percentage or share of crops is affected worldwide?"],
    "forecast": ["Will it get worse this season or next year? What do experts predict about the future?", "Is an outbreak expected in my region soon? What is the forecast?"],
    "legal": ["Is it legal or regulated, what do the laws, permits and lawsuits say?", "Can I sue someone or claim damages?"],
    "shopping": ["Where can I buy it, which online store or brand is cheapest?", "Which app, game, website or software should I use?"],
    "history": ["Who discovered it and when, what is its history, which famine or events were caused by it?", "How many people died or were affected historically?"],
    "research_news": ["Give me the latest research, newest studies, news or scientific papers about it.", "What do scientists currently say, what is the current research?"],
    "climate_trend": ["Is it increasing because of climate change or global warming?", "What is the environmental or carbon footprint of it?"],
}


def questions():
    inscope, unsup = [], []
    for f, kinds in (("rag_eval_set", None), ("rag_heldout_set", None), ("rag_heldout_h2_set", None), ("rag_heldout_h3_set", None), ("rag_heldout_h4_set", None), ("rag_heldout_h5_set", None),
                     ("rag_typo_h3b_set", None), ("rag_h6_set", None), ("rag_h7_set", None)):        # NEVER rag_h8_set
        for l in open(EVD / f"{f}.jsonl", encoding="utf-8"):
            if not l.strip():
                continue
            it = json.loads(l)
            if it["type"] in ("in_scope", "control", "multi_intent"):
                inscope.append(it["question"])
            elif it["type"] == "unsupported_topic":
                unsup.append(it["question"])
    return inscope, unsup


def main():
    t0 = time.time()
    bot = ChatbotService(KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base"))
    emb = bot._ensure_emb()
    names, sent = [], []
    for c, ss in PROTOTYPES.items():
        for s in ss:
            names.append(c), sent.append(s)
    P = np.asarray(emb.embed_documents(sent))
    inscope, unsup = questions()

    PS = np.asarray(emb.embed_documents(SUPPORTED))

    def scores(q):
        ql = " ".join(q.lower().split())
        ql, _ = bot._correct_spelling(ql)
        hits = bot._detect_docs(ql)
        qv = np.asarray(emb.embed_query(bot._mask_names(ql, hits)))
        return float((P @ qv).max()), float((PS @ qv).max())

    S_in = [scores(q) for q in inscope]
    S_un = [scores(q) for q in unsup]
    best = None
    for T in np.arange(0.30, 0.80, 0.01):
        for dlt in np.arange(-0.10, 0.20, 0.005):
            rule = lambda s: s[0] >= T and s[0] - s[1] >= dlt      # noqa: E731
            fr = sum(rule(s) for s in S_in)
            if fr:
                continue
            caught = sum(rule(s) for s in S_un)
            # among equally good parameters prefer the one farthest from the in-scope questions (largest slack on the in-scope side)
            slack = min(dlt_ for dlt_ in [min(s[1] - s[0] + dlt for s in S_in)] )
            key = (caught, slack)
            if best is None or key > best[0]:
                best = (key, float(round(T, 2)), float(round(dlt, 3)), caught)
    _, T, dlt, caught = best
    # safety slack: never sit at the very edge of the in-scope development data -- delta is moved 0.02 ABOVE the largest in-scope margin (fewer unsupported questions are caught, fewer in-scope
    # questions can ever be refused)
    dlt = float(round(max(s[0] - s[1] for s in S_in) + 0.02, 3))
    caught = sum(s[0] >= T and s[0] - s[1] >= dlt for s in S_un)
    res = {"created": time.strftime("%Y-%m-%d"), "embedder": "BAAI/bge-small-en-v1.5 (local, as used by the assistant)", "prototypes": {"unsupported": PROTOTYPES, "supported": SUPPORTED}, "T": T, "delta": dlt,
           "rule": "refuse when s_unsupported >= T and s_unsupported - s_supported >= delta (question masked of crop / disease names)",
           "development": {"in_scope_questions": len(S_in), "false_refusals": 0, "unsupported_questions": len(S_un), "caught": int(caught),
                           "largest_in_scope_margin": round(max(s[0] - s[1] for s in S_in), 3), "smallest_caught_margin": round(min([s[0] - s[1] for s in S_un if s[0] >= T and s[0] - s[1] >= dlt] or [0]), 3)},
           "provenance": "fitted by ml/rag/eval/fit_topic_detector.py on earlier question sets only (not on H8); zero false refusals of in-scope development questions is a hard constraint"}
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res["development"]), "T", T, "delta", dlt, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
