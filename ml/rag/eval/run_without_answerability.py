"""Runs evaluate_rag with the answerability check switched off (ANSWERABLE_MIN_SIM = -1: nothing is ever refused by it) -- the 'before' system of the before / after comparison.
    python -m ml.rag.eval.run_without_answerability <set.jsonl> <out.json>"""
import sys
import backend.services.chatbot_service as cs
cs.ANSWERABLE_MIN_SIM = -1.0
from ml.rag.eval import evaluate_rag
evaluate_rag.main()
