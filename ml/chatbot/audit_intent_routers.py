"""
audit_intent_routers.py
-----------------------
Re-measures the question-intent routers on the held-out TEST questions of the SYNTHETIC corpus
(ml/chatbot/data/intent_corpus.jsonl, split == "test"; template-level split, so test phrasings were never seen in training).
No training happens here; it only loads ml/chatbot/runs/intent_gru_v1/best.pt.

Routers compared:
  * keyword rules       -- ChatbotService._detect_intent (+ the "which diseases" regex); no match -> OUT_OF_SCOPE
  * GRU alone           -- the bi-GRU intent classifier
  * deployed hybrid     -- exactly how backend/services/chatbot_service.py combines them: the keyword rule when it fires,
                           the GRU only to fill a keyword miss (confidence >= GRU_MIN_CONF, not OUT_OF_SCOPE/LIST_DISEASES)

Writes ml/reports/intent_router_audit.json.   python -m ml.chatbot.audit_intent_routers

IMPORTANT: this corpus is synthetic and written by the same author as the keyword rules, so it flatters neither model as a
measure of real farmers' questions. It is a regression check, not evidence of real-world accuracy.
"""

import json

from sklearn.metrics import accuracy_score, f1_score

from backend.services.chatbot_service import GRU_MIN_CONF
from ml.chatbot.intent_model import IntentModel
from ml.chatbot.train_intent_gru import keyword_baseline
from ml.common.plantvillage_data import PROJECT_ROOT

CORPUS = PROJECT_ROOT / "ml" / "chatbot" / "data" / "intent_corpus.jsonl"
CKPT = PROJECT_ROOT / "ml" / "chatbot" / "runs" / "intent_gru_v1" / "best.pt"
OUT = PROJECT_ROOT / "ml" / "reports" / "intent_router_audit.json"


def main():
    rows = [json.loads(line) for line in open(CORPUS, encoding="utf-8")]
    test = [r for r in rows if r["split"] == "test"]
    truth = [r["intent"] for r in test]
    model = IntentModel.load(CKPT)
    gru = [model.predict(r["text"]) for r in test]
    gru_pred = [g[0] for g in gru]
    kw_pred = keyword_baseline(test)
    hybrid = []
    for kw, (g_intent, g_conf) in zip(kw_pred, gru):
        if kw != "OUT_OF_SCOPE":
            hybrid.append(kw)
        elif g_conf >= GRU_MIN_CONF and g_intent not in ("OUT_OF_SCOPE", "LIST_DISEASES"):
            hybrid.append(g_intent)
        else:
            hybrid.append("OUT_OF_SCOPE")
    report = {"n_test": len(test), "data": "SYNTHETIC template corpus (not KCC); test phrasing templates unseen in training",
              "gru_min_conf": GRU_MIN_CONF, "routers": {}}
    for name, pred in (("keyword_rules", kw_pred), ("gru_alone", gru_pred), ("deployed_hybrid", hybrid)):
        report["routers"][name] = {"accuracy": accuracy_score(truth, pred),
                                   "macro_f1": f1_score(truth, pred, average="macro", zero_division=0),
                                   "n_correct": sum(t == p for t, p in zip(truth, pred))}
    report["hybrid_changed_predictions_vs_keyword"] = sum(a != b for a, b in zip(kw_pred, hybrid))
    report["hybrid_better_than_keyword"] = report["routers"]["deployed_hybrid"]["accuracy"] > report["routers"]["keyword_rules"]["accuracy"]
    json.dump(report, open(OUT, "w", encoding="utf-8"), indent=2)
    for name, v in report["routers"].items():
        print(f"{name:16s} accuracy {v['accuracy']:.4f}  macro-F1 {v['macro_f1']:.4f}  ({v['n_correct']}/{len(test)})")
    print("predictions changed by adding the GRU to the keyword rules:", report["hybrid_changed_predictions_vs_keyword"])


if __name__ == "__main__":
    main()
