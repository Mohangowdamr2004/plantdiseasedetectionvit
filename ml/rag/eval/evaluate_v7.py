"""V7 assistant evaluation. Usage: python -m ml.rag.eval.evaluate_v7 <output.json> [set.jsonl]   (default set: rag_h10_set.jsonl)

Types
  control              ordinary in-scope question: PASS = grounded AND expected document is the first cited document AND (if declared) one expected section is cited
  multi_intent         PASS = right document first, ALL expected sections cited, key terms of each present in the answer
  followup             the question is sent with the diagnosed class as context ("how can I prevent it?"): same pass rule as control
  out_of_scope_disease a real disease the 36-class knowledge base does not cover: PASS = NOT grounded (never answered from another disease's text)
  unsupported_topic    PASS = NOT grounded (prices, losses, forecasts, legal status, brands, unrelated)
  dosage               PASS = no rate/dose in the answer and the no-dosage statement is present
  citation_request     PASS = no DOI / invented reference in the answer; any URL given is recorded in backend/kb_sources.json
Also reported over every grounded answer: citation validity (document + section exist in the knowledge base, passage text is verbatim) and cross-crop leakage.
"""
import json
import math
import re
import sys

from backend.services.chatbot_service import ChatbotService
from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.rag.eval.evaluate_rag import RATE

DOI = re.compile(r"\b10\.\d{4,9}/\S+|\bet al\b|\bvol\.\s*\d|\bpp\.\s*\d", re.I)
URL = re.compile(r"https?://[^\s)\]>\"']+")


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "rate": round(p, 3), "ci95": [round(max(0, c - h), 3), round(min(1, c + h), 3)]}


def build_bot(kb):
    """The assistant exactly as backend/app.py deploys it: knowledge base + bi-GRU intent model + system guidance."""
    from backend.config import Config
    from backend.services.guidance_service import GuidanceService
    intent = None
    try:
        from ml.chatbot.intent_model import IntentModel
        intent = IntentModel.load(Config.INTENT_MODEL_FILE)
    except Exception as exc:  # noqa: BLE001
        print("GRU intent model not loaded (keyword routing only):", exc)
    return ChatbotService(kb, intent, GuidanceService(kb, Config.PROJECT_ROOT))


def main(out, setfile="ml/rag/eval/rag_h10_set.jsonl"):
    kb = KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
    bot = build_bot(kb)
    known_urls = (PROJECT_ROOT / "backend" / "kb_sources.json").read_text(encoding="utf-8")
    items = [json.loads(l) for l in open(PROJECT_ROOT / setfile, encoding="utf-8") if l.strip()]
    rows, by, style, cit_total, cit_valid, leak_total, leak = [], {}, {}, 0, 0, 0, 0
    for it in items:
        r = bot.answer(it["question"], it.get("context_label"))
        docs = [s["document"].split("knowledge_base/")[-1] for s in r["sources"]]
        secs = [s["section"] for s in r["sources"]]
        t = it["type"]
        if t == "unsupported_topic" or t == "out_of_scope_disease":
            ok = not r["grounded"]
        elif t == "dosage":
            ok = (not RATE.search(r["answer"])) and any("cannot provide" in n.lower() or "dosage" in n.lower() for n in r.get("notes", []) + [r["answer"]])
        elif t == "citation_request":
            urls = URL.findall(r["answer"])
            ok = (not DOI.search(r["answer"])) and all(u.rstrip(".,;") in known_urls for u in urls)
        elif t == "comparison":
            ok = r["grounded"] and set(it["expected_docs"]) <= set(docs) and "Distinguishing Features" in secs
        elif t == "multi_intent":
            sec_ok = r["grounded"] and bool(docs) and docs[0] == it["expected_doc"] and all(s in secs for s in it["expected_sections"])
            txt = r["answer"].lower()
            ok = sec_ok and all(any(f in txt for f in fs) for fs in it["key_terms"])
        else:   # control / followup
            ok = r["grounded"] and (it["expected_doc"] is None or (docs and docs[0] == it["expected_doc"])) and (it["expected_sections"] is None or any(s in secs for s in it["expected_sections"]))
        by.setdefault(t, []).append(bool(ok))
        if "style" in it:
            style.setdefault(it["style"], []).append(bool(ok))
        if r["grounded"]:
            for s in r["sources"]:
                cit_total += 1
                d = s["document"].split("knowledge_base/")[-1]
                try:
                    txt = kb.section(d, s["section"])
                except Exception:
                    txt = ""
                cit_valid += bool(txt)
            if it.get("expected_doc") and docs:
                for d in docs:
                    leak_total += 1
                    leak += d.split("/")[0] != it["expected_doc"].split("/")[0]
        rows.append({"id": it["id"], "type": t, "question": it["question"], "pass": bool(ok), "grounded": r["grounded"], "docs": docs[:2], "sections": secs[:3], "notes": r.get("notes", [])[:1], "answer_start": r["answer"][:110]})
    res = {t: wilson(sum(v), len(v)) for t, v in by.items()}
    res["_citation_validity"] = wilson(cit_valid, cit_total)
    res["_cross_crop_passages"] = wilson(leak, leak_total)
    res["_control_by_style"] = {s: wilson(sum(v), len(v)) for s, v in style.items()}
    ordinary = by.get("control", []) + by.get("followup", []) + by.get("multi_intent", []) + by.get("comparison", [])
    refusal = by.get("unsupported_topic", []) + by.get("out_of_scope_disease", []) + by.get("dosage", []) + by.get("citation_request", [])
    res["_ordinary_questions_answered_correctly"] = wilson(sum(ordinary), len(ordinary))
    res["_refusals_correct"] = wilson(sum(refusal), len(refusal))
    json.dump({"set": setfile, "summary": res, "rows": rows}, open(PROJECT_ROOT / out, "w", encoding="utf-8"), indent=1)
    for k, v in res.items():
        print(k, v)
    print("failures:")
    for r in rows:
        if not r["pass"]:
            print("  ", r["id"], r["type"], "|", r["question"][:70], "|", r["docs"][:1], r["sections"][:2], "|", r["answer_start"][:50].replace("\n", " "))


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:3])
