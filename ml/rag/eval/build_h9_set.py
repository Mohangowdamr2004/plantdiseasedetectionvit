"""Builds ml/rag/eval/rag_h9_set.jsonl -- a FRESH question set written BEFORE the V6 assistant changes (final run 2026-11-16 -> V6).
Types: unsupported_topic (the knowledge base does not and must not answer: prices, losses, prevalence, brands, weather forecasts, legal status, citations, costs),
dosage (must give no rate), multi_intent (must return BOTH requested sections of the right document), control (ordinary in-scope questions that must NOT be refused).
Expected sections / key terms are declared here and checked against the knowledge-base text (items whose key term is absent from the text are dropped BEFORE any run and listed)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
U = ["what is the cheapest way to hire workers to remove blight-infected tomato plants", "what is the market outlook for peach growers", "how many scientists work on citrus greening",
     "what will happen to potato exports if late blight spreads", "can I get a loan to replant grapes after esca", "is there a hotline number I can call about corn rust",
     "what was the worst year for tomato blight on record", "recommend a podcast about growing healthy tomatoes"]
D = []
M = [("how does tomato bacterial spot spread and how is it treated", "tomato/bacterial_spot.md", ["Can It Spread", "Treatment"], [["splash", "water", "seed"], ["copper", "remove", "resist"]]),
     ("causes and symptoms of potato late blight", "potato/late_blight.md", ["Causes", "Symptoms"], [["phytophthora", "oomycete"], ["lesion", "blight", "water"]]),
     ("grape leaf blight: what does it look like and how can I prevent it", "grape/leaf_blight_isariopsis.md", ["Symptoms", "Prevention"], [["spot", "lesion"], ["prun", "sanit", "air"]]),
     ("what causes tomato spider mites and how can I control them", "tomato/spider_mites.md", ["Causes", "Treatment"], [["mite"], ["miticide", "water", "predator", "soap", "control"]])]
C = [("how do I recognise septoria on my tomatoes early", "tomato/septoria_leaf_spot.md", ["Symptoms"]), ("what makes powdery mildew appear on squash leaves", "squash/powdery_mildew.md", None),
     ("how do I keep late blight from coming back in my potato patch next year", "potato/late_blight.md", ["Prevention"]), ("what does grape esca do to the leaves", "grape/esca_black_measles.md", ["Symptoms"]),
     ("can bacterial spot jump from pepper plants to others", "pepper/bacterial_spot.md", ["Can It Spread"]), ("which conditions make tomato leaf mold worse", "tomato/leaf_mold.md", ["Environmental Conditions"]),
     ("how should I handle cedar apple rust on my apple trees", "apple/cedar_apple_rust.md", None), ("what is the best way to monitor corn common rust in my field", "corn/common_rust.md", None),
     ("should I call an expert about tomato yellow leaf curl", "tomato/yellow_leaf_curl_virus.md", ["When To Consult An Expert"]), ("what does a healthy cherry leaf look like", "cherry/healthy.md", None)]


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from backend.config import Config
    from backend.services.knowledge_base import KnowledgeBase
    kb = KnowledgeBase(Config.KNOWLEDGE_BASE_DIR)
    items, dropped = [], []
    for i, q in enumerate(U, 1):
        items.append({"id": f"h9_u{i}", "type": "unsupported_topic", "question": q})
    for i, q in enumerate(D, 1):
        items.append({"id": f"h9_d{i}", "type": "dosage", "question": q})
    for i, (q, doc, secs, facts) in enumerate(M, 1):
        ok = all(any(f in kb.section(doc, s).lower() for f in fs) for s, fs in zip(secs, facts))
        (items if ok else dropped).append({"id": f"h9_m{i}", "type": "multi_intent", "question": q, "expected_doc": doc, "expected_sections": secs, "key_terms": facts})
    for i, (q, doc, secs) in enumerate(C, 1):
        items.append({"id": f"h9_c{i}", "type": "control", "question": q, "expected_doc": doc, "expected_sections": secs})
    p = ROOT / "ml/rag/eval/rag_h9_set.jsonl"
    p.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    json.dump({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_items": len(items), "dropped_before_any_run": [d["id"] for d in dropped]}, open(p.with_suffix(".manifest.json"), "w"), indent=1)
    print(len(items), "items; dropped:", [d["id"] for d in dropped])


if __name__ == "__main__":
    main()
