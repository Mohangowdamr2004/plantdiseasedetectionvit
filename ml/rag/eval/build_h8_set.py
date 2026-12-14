"""Builds ml/rag/eval/rag_h8_set.jsonl -- a FRESH question set written BEFORE the V6 assistant changes (final run 2026-11-16 -> V6).
Types: unsupported_topic (the knowledge base does not and must not answer: prices, losses, prevalence, brands, weather forecasts, legal status, citations, costs),
dosage (must give no rate), multi_intent (must return BOTH requested sections of the right document), control (ordinary in-scope questions that must NOT be refused).
Expected sections / key terms are declared here and checked against the knowledge-base text (items whose key term is absent from the text are dropped BEFORE any run and listed)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
U = ["how much should I budget for managing corn northern leaf blight", "is a tomato late blight outbreak expected in my region this year", "what is the history of the irish potato blight",
     "which online store has the cheapest copper fungicide", "are farmers getting subsidies because of citrus greening", "how many hectares of grapes are affected by black rot in europe",
     "what do experts predict about the future spread of huanglongbing", "can I sue the nursery that sold me plants with peach bacterial spot", "what is the carbon footprint of fungicide use on potatoes",
     "give me the newest studies about powdery mildew on squash", "what is the average income of a tomato grower dealing with early blight", "is there a mobile game about plant diseases"]
D = []
M = [("what are the causes of corn gray leaf spot and how can it be controlled", "corn/cercospora_gray_leaf_spot.md", ["Causes", "Treatment"], [["cercospora", "fungus"], ["fungicide", "resist", "rotat"]]),
     ("symptoms of strawberry leaf scorch and ways to prevent it", "strawberry/leaf_scorch.md", ["Symptoms", "Prevention"], [["purple", "scorch", "spot"], ["resist", "spac", "air", "remove"]]),
     ("pepper bacterial spot: how does it spread and what can I do about it", "pepper/bacterial_spot.md", ["Can It Spread", "Treatment"], [["seed", "splash", "water"], ["copper", "remove", "resist"]]),
     ("tomato yellow leaf curl virus causes and prevention", "tomato/yellow_leaf_curl_virus.md", ["Causes", "Prevention"], [["whitefl", "virus"], ["whitefl", "resist", "net"]])]
C = [("how does tomato late blight overwinter", "tomato/late_blight.md", None), ("what should I remove from the field after potato early blight", "potato/early_blight.md", None),
     ("which temperatures does corn common rust like", "corn/common_rust.md", ["Environmental Conditions"]), ("how do I know if my grape leaves have black rot", "grape/black_rot.md", ["Symptoms"]),
     ("what are warning signs that citrus greening is getting worse", "orange/huanglongbing_citrus_greening.md", ["Warning Signs"]), ("how can I stop septoria spreading on my tomatoes", "tomato/septoria_leaf_spot.md", None),
     ("what makes apple leaves develop cedar apple rust", "apple/cedar_apple_rust.md", ["Causes"]), ("when is it time to see an agronomist about squash powdery mildew", "squash/powdery_mildew.md", ["When To Consult An Expert"]),
     ("how does yellow leaf curl virus travel between tomato plants", "tomato/yellow_leaf_curl_virus.md", ["Can It Spread"]), ("what is the first thing to do if I see late blight on my potatoes", "potato/late_blight.md", ["Immediate Action"])]


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from backend.config import Config
    from backend.services.knowledge_base import KnowledgeBase
    kb = KnowledgeBase(Config.KNOWLEDGE_BASE_DIR)
    items, dropped = [], []
    for i, q in enumerate(U, 1):
        items.append({"id": f"h8_u{i}", "type": "unsupported_topic", "question": q})
    for i, q in enumerate(D, 1):
        items.append({"id": f"h8_d{i}", "type": "dosage", "question": q})
    for i, (q, doc, secs, facts) in enumerate(M, 1):
        ok = all(any(f in kb.section(doc, s).lower() for f in fs) for s, fs in zip(secs, facts))
        (items if ok else dropped).append({"id": f"h8_m{i}", "type": "multi_intent", "question": q, "expected_doc": doc, "expected_sections": secs, "key_terms": facts})
    for i, (q, doc, secs) in enumerate(C, 1):
        items.append({"id": f"h8_c{i}", "type": "control", "question": q, "expected_doc": doc, "expected_sections": secs})
    p = ROOT / "ml/rag/eval/rag_h8_set.jsonl"
    p.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    json.dump({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_items": len(items), "dropped_before_any_run": [d["id"] for d in dropped]}, open(p.with_suffix(".manifest.json"), "w"), indent=1)
    print(len(items), "items; dropped:", [d["id"] for d in dropped])


if __name__ == "__main__":
    main()
