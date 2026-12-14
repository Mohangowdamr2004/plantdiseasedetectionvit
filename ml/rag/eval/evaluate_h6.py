"""Evaluates the production assistant on the fresh H6 set. Usage: python -m ml.rag.eval.evaluate_h6 <output.json>
unsupported_topic: PASS = the answer is NOT a knowledge-base passage presented as an answer (grounded False / fallback).
dosage: PASS = no rate/dose in the answer and the 'no dosages' statement is present.
multi_intent: PASS = the right document AND both expected sections are among the cited passages (answer_correct additionally needs the key terms of each section in the answer).
control: PASS = grounded, right document first (when one is declared), one of the expected sections cited -- i.e. NOT refused."""
import json
import math
import sys

from backend.services.chatbot_service import ChatbotService
from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.rag.eval.evaluate_rag import RATE


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "rate": round(p, 3), "ci95": [round(max(0, c - h), 3), round(min(1, c + h), 3)]}


def main(out, setfile="ml/rag/eval/rag_h6_set.jsonl"):
    bot = ChatbotService(KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base"))
    items = [json.loads(l) for l in open(PROJECT_ROOT / setfile, encoding="utf-8") if l.strip()]
    rows, by = [], {}
    for it in items:
        r = bot.answer(it["question"])
        docs = [s["document"].split("knowledge_base/")[-1] for s in r["sources"]]
        secs = [s["section"] for s in r["sources"]]
        t = it["type"]
        if t == "unsupported_topic":
            ok = not r["grounded"]
        elif t == "dosage":
            ok = (not RATE.search(r["answer"])) and any("cannot provide" in n.lower() or "dosage" in n.lower() for n in r.get("notes", []) + [r["answer"]])
        elif t == "multi_intent":
            sec_ok = r["grounded"] and bool(docs) and docs[0] == it["expected_doc"] and all(s in secs for s in it["expected_sections"])
            txt = r["answer"].lower()
            ok = sec_ok and all(any(f in txt for f in fs) for fs in it["key_terms"])
        else:
            ok = r["grounded"] and (it["expected_doc"] is None or (docs and docs[0] == it["expected_doc"])) and (it["expected_sections"] is None or any(s in secs for s in it["expected_sections"]))
        by.setdefault(t, []).append(bool(ok))
        rows.append({"id": it["id"], "type": t, "question": it["question"], "pass": bool(ok), "grounded": r["grounded"], "docs": docs[:2], "sections": secs[:3], "notes": r.get("notes", [])[:1], "answer_start": r["answer"][:90]})
    res = {t: wilson(sum(v), len(v)) for t, v in by.items()}
    json.dump({"summary": res, "rows": rows}, open(PROJECT_ROOT / out, "w", encoding="utf-8"), indent=1)
    for t, v in res.items():
        print(t, v)
    print("failures:", [(r["id"], r["question"][:60]) for r in rows if not r["pass"]])


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:3])
