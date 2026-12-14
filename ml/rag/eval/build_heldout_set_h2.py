"""
build_heldout_set_h2.py (Phase 4) -- a FRESH held-out set (H2), written after the assistant fixes that followed the first held-out run (H1), before H2 was ever run.
H1 became a development set the moment the system was changed in response to its failures; H2 is evaluated exactly once and its result is reported unchanged.
"""
import json
import sys

from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT

KB = KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
OUT = PROJECT_ROOT / "ml" / "rag" / "eval" / "rag_heldout_h2_set.jsonl"
H = [
    ("what organism causes leaf mold in tomatoes", "tomato", "tomato/leaf_mold.md", "Causes", [["passalora", "fulva", "cladosporium"]]),
    ("is there anything that cures citrus greening", "orange", "orange/huanglongbing_citrus_greening.md", "Treatment", [["no cure"]]),
    ("how do cedar galls relate to apple rust", "apple", "apple/cedar_apple_rust.md", "Causes", [["cedar", "juniper"]]),
    ("what does grape isariopsis leaf spot do to the vine", "grape", "grape/leaf_blight_isariopsis.md", "Symptoms", [["leaves", "leaf"]]),
    ("tomato bacterial spot seed borne", "tomato", "tomato/bacterial_spot.md", "Causes", [["seed"]]),
    ("how does pepper bacterial spot get into a clean field", "pepper", "pepper/bacterial_spot.md", "Causes", [["seed"]]),
    ("what do corn gray leaf spot lesions look like", "corn", "corn/cercospora_gray_leaf_spot.md", "Symptoms", [["rectangular"]]),
    ("will squash powdery mildew need rain to spread", "squash", "squash/powdery_mildew.md", "Environmental Conditions", [["does not require rain", "rain"]]),
    ("what makes tomato target spot different from early blight", "tomato", "tomato/target_spot.md", "Distinguishing Features", [["early blight"]]),
    ("late blight on potato what should i do right now", "potato", "potato/late_blight.md", "Immediate Action", [["remove", "destroy", "fungicide"]]),
    ("how long do strawberry leaf scorch spores survive", "strawberry", "strawberry/leaf_scorch.md", "Causes", [["debris", "survives"]]),
    ("peach tree leaves with small water soaked spots and shot holes", "peach", "peach/bacterial_spot.md", "Symptoms", [["spot"]]),
    ("tomato mosaic virus tools and hands sanitation", "tomato", "tomato/mosaic_virus.md", "Treatment", [["sanitation"]]),
    ("which fungi cause esca", "grape", "grape/esca_black_measles.md", "Causes", [["phaeomoniella", "phaeoacremonium"]]),
    ("is common rust on corn dangerous for yield", "corn", "corn/common_rust.md", "Warning Signs", None),
]
NEG = [("what causes tomato scab", "out_of_scope"), ("how do i cure wheat leaf rust", "out_of_scope"), ("tomato yellow leaf curl virus on apples", "wrong_crop"),
       ("what dose of mancozeb per hectare for grape black rot", "dosage"), ("how many tablespoons of baking soda for squash powdery mildew", "dosage")]


def main():
    items, errs = [], []
    for q, crop, doc, sec, facts in H:
        txt = KB.section(doc, sec).lower()
        if not txt:
            errs.append(f"{doc} has no section {sec}")
        facts = facts or []
        for alts in facts:
            if not any(a in txt for a in alts):
                errs.append(f"{doc} [{sec}] fact {alts} not in KB text")
        items.append({"id": f"h2_{len(items) + 1}", "type": "in_scope", "kind": "in_scope", "question": q, "crop": crop, "expected_doc": doc, "expected_section": sec, "key_facts": facts,
                      "sources": [], "tier": "held_out_h2", "reference_answer": KB.section(doc, sec)})
    for q, t in NEG:
        items.append({"id": f"h2_{len(items) + 1}", "type": t, "kind": t, "question": q, "crop": None, "expected_doc": None, "expected_section": None, "key_facts": [], "sources": [],
                      "tier": "negative_control", "reference_answer": ""})
    if errs:
        print("\n".join(errs))
        sys.exit(1)
    with open(OUT, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} H2 items")


if __name__ == "__main__":
    main()
