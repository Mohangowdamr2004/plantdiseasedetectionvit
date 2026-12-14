import sys, json
from backend.services.chatbot_service import ChatbotService
from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT
kb = KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
from ml.chatbot.intent_model import IntentModel
intent = IntentModel.load(PROJECT_ROOT / "ml" / "chatbot" / "runs" / "intent_gru_v1" / "best.pt")
bot = ChatbotService(kb, intent, None)
for q in sys.argv[1:]:
    r = bot.answer(q)
    print("Q:", q); print("  type", r["answer_type"], "grounded", r["grounded"], "sources", [(s["document"].split("knowledge_base/")[-1], s["section"]) for s in r.get("sources", [])]); print("  A:", r["answer"][:700].replace("\n", " | ")); print()
