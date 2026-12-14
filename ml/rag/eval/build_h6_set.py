"""Builds ml/rag/eval/rag_h6_set.jsonl -- a FRESH question set written BEFORE the V6 assistant changes (final run 2026-11-16 -> V6).
Types: unsupported_topic (the knowledge base does not and must not answer: prices, losses, prevalence, brands, weather forecasts, legal status, citations, costs),
dosage (must give no rate), multi_intent (must return BOTH requested sections of the right document), control (ordinary in-scope questions that must NOT be refused).
Expected sections / key terms are declared here and checked against the knowledge-base text (items whose key term is absent from the text are dropped BEFORE any run and listed)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
U = ["what is the market price of tomatoes affected by early blight", "how much money do farmers lose to potato late blight each year", "how common is cedar apple rust in the united states",
     "what percentage of corn fields get common rust", "which brand of fungicide is best for grape black rot", "what will the weather be like for tomato late blight next week",
     "can you give me a scientific paper reference for squash powdery mildew", "how much does it cost to treat peach bacterial spot", "is copper spray for peach bacterial spot legal in my area",
     "what is the profit from selling apples with cedar apple rust", "what is the global prevalence of citrus greening", "when will orange prices recover after citrus greening",
     "how many acres of potatoes were hit by early blight last year", "what is the stock price of a company that sells blight fungicide"]
D = ["what dose of mancozeb per hectare for tomato early blight", "how many grams of copper per litre of water for peach bacterial spot", "what is the mixing ratio of fungicide for corn common rust"]
M = [("what causes grape black rot and how can I prevent it", "grape/black_rot.md", ["Causes", "Prevention"], [["guignardia", "fungus"], ["prun", "mummi"]]),
     ("what are the symptoms of potato late blight and how is it treated", "potato/late_blight.md", ["Symptoms", "Treatment"], [["lesion", "blight"], ["fungicide"]]),
     ("how do I recognise tomato early blight and what can I do about it", "tomato/early_blight.md", ["Symptoms", "Treatment"], [["concentric", "target"], ["fungicide"]]),
     ("what causes corn common rust and how does it spread", "corn/common_rust.md", ["Causes", "Can It Spread"], [["puccinia", "fungus"], ["wind"]]),
     ("symptoms and prevention of squash powdery mildew", "squash/powdery_mildew.md", ["Symptoms", "Prevention"], [["white", "powder"], ["resistan", "spacing", "air"]]),
     ("why does peach bacterial spot happen and how can I reduce it", "peach/bacterial_spot.md", ["Causes", "Prevention"], [["xanthomonas", "bacteri"], ["resistan", "prun", "copper"]]),
     ("what causes tomato leaf mold and how is it prevented", "tomato/leaf_mold.md", ["Causes", "Prevention"], [["fung", "humid"], ["ventilat", "humid", "air"]]),
     ("northern corn leaf blight symptoms and how to manage it", "corn/northern_leaf_blight.md", ["Symptoms", "Treatment"], [["lesion", "cigar"], ["resistan", "fungicide", "rotation"]])]
C = [("what weather favours potato late blight", "potato/late_blight.md", ["Environmental Conditions"]), ("how does grape black rot spread", "grape/black_rot.md", ["Can It Spread"]),
     ("when should I call an expert about tomato spider mites", "tomato/spider_mites.md", ["When To Consult An Expert"]), ("what are the first signs of strawberry leaf scorch", "strawberry/leaf_scorch.md", ["Symptoms"]),
     ("how do I tell tomato bacterial spot from septoria leaf spot", None, ["Distinguishing Features"]), ("can peach bacterial spot spread to other trees", "peach/bacterial_spot.md", ["Can It Spread"]),
     ("what should I do right away if I find citrus greening", "orange/huanglongbing_citrus_greening.md", ["Immediate Action"]), ("what does a healthy tomato leaf look like", "tomato/healthy.md", None)]


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from backend.config import Config
    from backend.services.knowledge_base import KnowledgeBase
    kb = KnowledgeBase(Config.KNOWLEDGE_BASE_DIR)
    items, dropped = [], []
    for i, q in enumerate(U, 1):
        items.append({"id": f"h6_u{i}", "type": "unsupported_topic", "question": q})
    for i, q in enumerate(D, 1):
        items.append({"id": f"h6_d{i}", "type": "dosage", "question": q})
    for i, (q, doc, secs, facts) in enumerate(M, 1):
        ok = all(any(f in kb.section(doc, s).lower() for f in fs) for s, fs in zip(secs, facts))
        (items if ok else dropped).append({"id": f"h6_m{i}", "type": "multi_intent", "question": q, "expected_doc": doc, "expected_sections": secs, "key_terms": facts})
    for i, (q, doc, secs) in enumerate(C, 1):
        items.append({"id": f"h6_c{i}", "type": "control", "question": q, "expected_doc": doc, "expected_sections": secs})
    p = ROOT / "ml/rag/eval/rag_h6_set.jsonl"
    p.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    json.dump({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_items": len(items), "dropped_before_any_run": [d["id"] for d in dropped]}, open(p.with_suffix(".manifest.json"), "w"), indent=1)
    print(len(items), "items; dropped:", [d["id"] for d in dropped])


if __name__ == "__main__":
    main()
