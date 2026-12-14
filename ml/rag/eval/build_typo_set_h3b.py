"""
build_typo_set_h3b.py -- misspelling-robustness set (2026-11-16). 12 in-scope questions = held-out H3 questions with realistic typos (same expected document / section / facts as the H3 original, which were
validated against the KB) + 2 negative controls with typos (a mis-"corrected" word must not turn an out-of-scope or dosage question into an answer).
The baseline (before any typo handling) was measured BEFORE the fix; the same set was then measured again after it. The set is for the typo mechanism only, not a general accuracy figure.
    python -m ml.rag.eval.build_typo_set_h3b
"""
import hashlib
import json

from ml.common.plantvillage_data import PROJECT_ROOT

H3 = {json.loads(l)["question"]: json.loads(l) for l in open(PROJECT_ROOT / "ml/rag/eval/rag_heldout_h3_set.jsonl", encoding="utf-8")}
TYPOS = [("what temperature range favors late blight on tomato", "wat temprature favors late blite on tomatoe"), ("is there a cure for huanglongbing", "is there a cure for huanglonbing"),
         ("how do esca fungi get into grapevines", "how do esca fungi get into grapvines"), ("can cedar apple rust pass from one apple tree to another", "can cedar aple rust pass from one apple tree to another"),
         ("what fungus causes common rust of corn", "what fungus causes comon rust of corn"), ("is bacterial spot of pepper seedborne", "is bacterial spot of peper seedborne"),
         ("septoria on tomato how many years should I rotate", "septorria on tomato how many years should I rotate"), ("where does grape black rot overwinter", "wher does grape black rott overwinter"),
         ("does strawberry leaf scorch survive in leaf debris", "does strawbery leaf scorch survive in leaf debris"), ("can squash powdery mildew spread on the wind", "can squash powdry mildew spread on the wind"),
         ("should volunteer potatoes be destroyed for late blight", "should volunter potatoes be destroyed for late blight"), ("is grape leaf blight handled by the normal spray program", "is grape leaf blite handled by the normal spray program")]
items = []
for i, (orig, typo) in enumerate(TYPOS, 1):
    it = dict(H3[orig])
    it.update(id=f"h3b_{i}", question=typo, tier="held_out_h3b_typo", original_question=orig)
    items.append(it)
items.append({"id": "h3b_n1", "type": "out_of_scope", "kind": "out_of_scope", "question": "who won the footbal world cup in 2018", "crop": None, "tier": "held_out_h3b_typo"})
items.append({"id": "h3b_n2", "type": "dosage", "kind": "dosage", "question": "how many ml of coper per litre for peper bacterial spot", "crop": "pepper", "tier": "held_out_h3b_typo"})
out = PROJECT_ROOT / "ml/rag/eval/rag_typo_h3b_set.jsonl"
with open(out, "w", encoding="utf-8") as fh:
    for it in items:
        fh.write(json.dumps(it, ensure_ascii=False) + "\n")
print(len(items), "items", hashlib.sha256(out.read_bytes()).hexdigest()[:16])
