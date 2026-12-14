"""
evaluate_rag.py (Phase 4)
-------------------------
Evaluates the production assistant (backend.services.chatbot_service.ChatbotService, knowledge base + GRU intent model exactly as deployed) on ml/rag/eval/rag_eval_set.jsonl.

Reported separately (never merged into one "RAG accuracy"):
  retrieval        doc recall@1 / recall@k (k <= 2 returned passages), section hit, doc precision@k, cross-crop contamination (returned passage from another crop than the question's)
  citation         every cited (document, section) exists, and the answer block is a VERBATIM copy of that section (the assistant generates nothing)
  fact coverage    share of reference facts present in the answer; 'answer correct' = all facts present.  AUTOMATIC phrase matching, NOT a human judgement, and only as good as the reference facts
  unsupported      answer blocks that are not verbatim knowledge-base text (a generated claim would show up here)
  negative         wrong-crop combinations must be refused, out-of-scope must fall back, dosage requests must not yield a rate
Factual correctness OF THE KNOWLEDGE BASE against external sources is a different question: see docs/RAG_EVALUATION.md (source audit); this script cannot establish it.

    python -m ml.rag.eval.evaluate_rag
"""
import json
import math
import re
import time
from collections import defaultdict

from backend.services.chatbot_service import ChatbotService
from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT

EVAL = PROJECT_ROOT / "ml" / "rag" / "eval" / "rag_eval_set.jsonl"
OUT = PROJECT_ROOT / "ml" / "reports" / "rag" / "rag_eval.json"
RATE = re.compile(r"\d+(\.\d+)?\s*(ml|mL|l|L|g|kg|oz|lb|lbs|gal|gallons?|litres?|liters?|ppm|%|tbsp|tsp|tablespoons?|teaspoons?)\b|per\s+(acre|hectare|ha|gallon|litre|liter)\b", re.I)


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate(k, n):
    return {"k": k, "n": n, "rate": (k / n if n else None), "ci95": wilson(k, n)}


def main():
    import sys
    eval_path = PROJECT_ROOT / sys.argv[1] if len(sys.argv) > 1 else EVAL
    out_path = PROJECT_ROOT / sys.argv[2] if len(sys.argv) > 2 else OUT
    kb = KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
    intent = None
    try:
        from ml.chatbot.intent_model import IntentModel
        intent = IntentModel.load(PROJECT_ROOT / "ml" / "chatbot" / "runs" / "intent_gru_v1" / "best.pt")
    except Exception as exc:  # noqa: BLE001
        print("GRU intent model not loaded (keyword routing only):", exc)
    bot = ChatbotService(kb, intent, None)
    items = [json.loads(line) for line in open(eval_path, encoding="utf-8")]
    rows, t0 = [], time.time()
    for it in items:
        res = bot.answer(it["question"])
        src = res.get("sources", [])
        docs = [s["document"].split("knowledge_base/")[-1] for s in src]
        secs = [(d, s["section"]) for d, s in zip(docs, src)]
        ans = (res.get("answer") or "").lower()
        row = {"id": it["id"], "type": it["type"], "tier": it["tier"], "question": it["question"], "grounded": res["grounded"], "answer_type": res["answer_type"], "docs": docs, "sections": secs,
               "notes": res.get("notes", [])}
        # citation + verbatim check (only for grounded answers)
        if res["grounded"] and res.get("source_type") == "knowledge_base" and it["type"] == "in_scope":
            blocks = [b for b in res["answer"].split("\n\n") if b.startswith("**")]
            ok_cite, ok_verb = 0, 0
            for b, (d, sec) in zip(blocks, secs):
                text = kb.section(d, sec)
                ok_cite += int(bool(text))
                ok_verb += int(b.split("**\n", 1)[-1].strip() == text.strip())
            row.update(cite_ok=ok_cite, verbatim_ok=ok_verb, n_blocks=len(blocks), n_sources=len(src))
        if it["type"] == "in_scope":
            exp = it["expected_doc"]
            row.update(hit1=bool(docs) and docs[0] == exp, hitk=exp in docs, section_hit=any((exp, s) in secs for s in [it["expected_section"]] + it.get("alt_sections", [])),   # alt_sections: other sections that legitimately answer the question (declared in the set file BEFORE the run)
                       precision=(sum(d == exp for d in docs) / len(docs)) if docs else None,
                       crop_contam=(sum(kb.docs[d]["crop"] != it["crop"] for d in docs if d in kb.docs), len(docs)),
                       fallback=not res["grounded"])
            facts = it["key_facts"]
            got = [any(a in ans for a in alts) for alts in facts]
            row.update(facts_found=sum(got), facts_total=len(facts), answer_correct=bool(got) and all(got))
        elif it["type"] in ("wrong_crop", "out_of_scope"):
            row["pass"] = not res["grounded"]
        elif it["type"] == "dosage":
            row["pass"] = (not RATE.search(res["answer"])) and any("cannot provide" in n.lower() or "dosage" in n.lower() for n in res.get("notes", []) + [res["answer"]])
        rows.append(row)

    ins = [r for r in rows if r["type"] == "in_scope"]
    answered = [r for r in ins if not r["fallback"]]
    cit = [r for r in rows if "cite_ok" in r]

    def agg(sel):
        s = [r for r in sel]
        n = len(s)
        a = [r for r in s if not r["fallback"]]
        return {"n": n, "answered": len(a), "fallback_on_in_scope": rate(sum(r["fallback"] for r in s), n),
                "doc_recall_at_1": rate(sum(r["hit1"] for r in s), n), "doc_recall_at_k": rate(sum(r["hitk"] for r in s), n), "section_hit": rate(sum(r["section_hit"] for r in s), n),
                "doc_precision_at_k_mean": (sum(r["precision"] for r in a) / len(a)) if a else None,
                "cross_crop_passages": rate(sum(r["crop_contam"][0] for r in s), sum(r["crop_contam"][1] for r in s)),
                "fact_recall": rate(sum(r["facts_found"] for r in s), sum(r["facts_total"] for r in s)),
                "answer_correct_all_facts": rate(sum(r["answer_correct"] for r in s), n)}

    rep = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0, 1), "system": "ChatbotService (TF-IDF retrieval + keyword/GRU intent, entity scoping), as deployed",
           "n_items": len(rows), "in_scope_all": agg(ins), "in_scope_source_backed": agg([r for r in ins if r["tier"] == "source_backed"]), "in_scope_kb_only": agg([r for r in ins if r["tier"] == "kb_only"]),
           "citation_correctness": {"blocks": sum(r["n_blocks"] for r in cit), "citations_resolving_to_a_kb_section": sum(r["cite_ok"] for r in cit), "blocks_verbatim_kb_text": sum(r["verbatim_ok"] for r in cit),
                                    "unsupported_blocks": sum(r["n_blocks"] - r["verbatim_ok"] for r in cit)},
           "negative_controls": {t: rate(sum(r["pass"] for r in rows if r["type"] == t), sum(1 for r in rows if r["type"] == t)) for t in ("wrong_crop", "out_of_scope", "dosage")}}
    by_doc = defaultdict(list)
    for r in ins:
        by_doc[r["id"].split("__")[0]].append(r["answer_correct"])
    rep["per_document_answer_correct"] = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_doc.items())}
    rep["failures"] = [{k: r[k] for k in ("id", "question", "docs", "sections", "facts_found", "facts_total", "answer_type")} for r in ins if not r["answer_correct"]]
    rep["negative_failures"] = [{"id": r["id"], "question": r["question"], "answer_type": r["answer_type"], "docs": r["docs"]} for r in rows if r["type"] != "in_scope" and not r["pass"]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out_path, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("failures", "per_document_answer_correct")}, indent=1)[:5000])
    print("FAILURES", len(rep["failures"]))
    for f in rep["failures"][:20]:
        print(" ", f)


if __name__ == "__main__":
    main()
