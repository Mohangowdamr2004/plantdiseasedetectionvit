"""Runs the PRE-V6 assistant (backups/pre_v6/chatbot_service.py.bak, loaded as a separate module) on a question set of ml/rag/eval/evaluate_h6.py format, for an honest before/after.
    python -m ml.rag.eval.baseline_on_set ml/rag/eval/rag_h7_set.jsonl"""
import importlib.util
import json
import sys

from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.rag.eval.evaluate_rag import RATE
from ml.rag.eval.evaluate_h6 import wilson


def main(setfile):
    import importlib.machinery as im
    spec = importlib.util.spec_from_loader("chatbot_pre_v6", im.SourceFileLoader("chatbot_pre_v6", str(PROJECT_ROOT / "backups" / "pre_v6" / "chatbot_service.py.bak")))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bot = mod.ChatbotService(KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base"))
    by = {}
    for l in open(PROJECT_ROOT / setfile, encoding="utf-8"):
        if not l.strip():
            continue
        it = json.loads(l)
        r = bot.answer(it["question"])
        docs = [s["document"].split("knowledge_base/")[-1] for s in r["sources"]]
        secs = [s["section"] for s in r["sources"]]
        t = it["type"]
        if t == "unsupported_topic":
            ok = not r["grounded"]
        elif t == "dosage":
            ok = (not RATE.search(r["answer"])) and any("cannot provide" in n.lower() or "dosage" in n.lower() for n in r.get("notes", []) + [r["answer"]])
        elif t == "multi_intent":
            txt = r["answer"].lower()
            ok = r["grounded"] and bool(docs) and docs[0] == it["expected_doc"] and all(s in secs for s in it["expected_sections"]) and all(any(f in txt for f in fs) for fs in it["key_terms"])
        else:
            ok = r["grounded"] and (it["expected_doc"] is None or (docs and docs[0] == it["expected_doc"])) and (it["expected_sections"] is None or any(s in secs for s in it["expected_sections"]))
        by.setdefault(t, []).append(bool(ok))
    for t, v in by.items():
        print("PRE-V6", t, wilson(sum(v), len(v)))


if __name__ == "__main__":
    main(sys.argv[1])
