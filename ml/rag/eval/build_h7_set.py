"""Builds ml/rag/eval/rag_h7_set.jsonl -- a FRESH question set written BEFORE the V6 assistant changes (final run 2026-11-16 -> V6).
Types: unsupported_topic (the knowledge base does not and must not answer: prices, losses, prevalence, brands, weather forecasts, legal status, citations, costs),
dosage (must give no rate), multi_intent (must return BOTH requested sections of the right document), control (ordinary in-scope questions that must NOT be refused).
Expected sections / key terms are declared here and checked against the knowledge-base text (items whose key term is absent from the text are dropped BEFORE any run and listed)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
U = ["how expensive is it to replace grape vines hit by esca", "are there any lawsuits about citrus greening", "what are the worldwide figures for potato late blight outbreaks",
     "who discovered tomato mosaic virus", "will tomato yellow leaf curl virus be worse this summer", "which supermarket sells resistant tomato seeds",
     "is early blight of tomato increasing because of climate change", "how many people died in the potato blight famine", "what is the best app to track corn rust",
     "can I get compensation for my crop lost to citrus greening", "how much yield will I lose to peach bacterial spot", "tell me the latest research on tomato leaf mold"]
D = []
M = [("causes and treatment of tomato septoria leaf spot", "tomato/septoria_leaf_spot.md", ["Causes", "Treatment"], [["septoria", "fungus"], ["fungicide", "remove"]]),
     ("symptoms and spread of grape black rot", "grape/black_rot.md", ["Symptoms", "Can It Spread"], [["spot", "lesion"], ["rain", "spore", "wind", "splash"]]),
     ("how is potato early blight caused and prevented", "potato/early_blight.md", ["Causes", "Prevention"], [["alternaria", "fungus"], ["rotat", "mulch", "sanit"]]),
     ("tomato late blight symptoms and what to do about it", "tomato/late_blight.md", ["Symptoms", "Treatment"], [["lesion", "water", "blight"], ["fungicide", "remove", "destroy"]])]
C = [("what is the cause of corn gray leaf spot", "corn/cercospora_gray_leaf_spot.md", ["Causes"]), ("does strawberry leaf scorch spread by rain splash", "strawberry/leaf_scorch.md", ["Can It Spread", "Environmental Conditions"]),
     ("how do I avoid spider mites on tomato", "tomato/spider_mites.md", ["Prevention"]), ("what are the signs of esca in grapevines", "grape/esca_black_measles.md", ["Symptoms"]),
     ("how can I protect peppers from bacterial spot", "pepper/bacterial_spot.md", ["Prevention"]), ("how do I treat tomato mosaic virus", "tomato/mosaic_virus.md", ["Treatment"]),
     ("what conditions favour tomato leaf mold", "tomato/leaf_mold.md", ["Environmental Conditions"]), ("is tomato target spot dangerous for the plant", "tomato/target_spot.md", None),
     ("how can I recognise cherry powdery mildew early", "cherry/powdery_mildew.md", ["Symptoms"]), ("what does a healthy potato plant look like", "potato/healthy.md", None)]


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from backend.config import Config
    from backend.services.knowledge_base import KnowledgeBase
    kb = KnowledgeBase(Config.KNOWLEDGE_BASE_DIR)
    items, dropped = [], []
    for i, q in enumerate(U, 1):
        items.append({"id": f"h7_u{i}", "type": "unsupported_topic", "question": q})
    for i, q in enumerate(D, 1):
        items.append({"id": f"h7_d{i}", "type": "dosage", "question": q})
    for i, (q, doc, secs, facts) in enumerate(M, 1):
        ok = all(any(f in kb.section(doc, s).lower() for f in fs) for s, fs in zip(secs, facts))
        (items if ok else dropped).append({"id": f"h7_m{i}", "type": "multi_intent", "question": q, "expected_doc": doc, "expected_sections": secs, "key_terms": facts})
    for i, (q, doc, secs) in enumerate(C, 1):
        items.append({"id": f"h7_c{i}", "type": "control", "question": q, "expected_doc": doc, "expected_sections": secs})
    p = ROOT / "ml/rag/eval/rag_h7_set.jsonl"
    p.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    json.dump({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_items": len(items), "dropped_before_any_run": [d["id"] for d in dropped]}, open(p.with_suffix(".manifest.json"), "w"), indent=1)
    print(len(items), "items; dropped:", [d["id"] for d in dropped])


if __name__ == "__main__":
    main()
