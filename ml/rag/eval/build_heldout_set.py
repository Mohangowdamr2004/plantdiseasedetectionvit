"""
build_heldout_set.py (Phase 4)
------------------------------
A SECOND, held-out question set: colloquial wording, synonyms (maize / capsicum), misspellings, symptom-only descriptions and unanchored questions, written AFTER the main set had been
tuned against and BEFORE this set was ever run. It is evaluated once; the system is not changed in response to its result (any later change would make it a development set).
Reference docs / sections / facts are validated against the knowledge-base text only (so a reference can never demand something the KB does not say); the external-source tier is the
same as in build_eval_set.py.
"""
import json
import sys

from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT

KB = KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
OUT = PROJECT_ROOT / "ml" / "rag" / "eval" / "rag_heldout_set.jsonl"

# (question, crop, doc, section, facts, kind) ; kind: in_scope | symptom_only | typo
H = [
    ("what is the pathogen behind the irish potato famine blight in potatoes", "potato", "potato/late_blight.md", "Causes", [["phytophthora infestans"]], "in_scope"),
    ("my maize leaves have long cigar shaped tan lesions what disease is it", "corn", "corn/northern_leaf_blight.md", "Symptoms", [["cigar"]], "symptom_only"),
    ("capsicum bacterial spot treatment", "pepper", "pepper/bacterial_spot.md", "Treatment", [["copper"]], "in_scope"),
    ("can powdery mildew on cherries be spread by wind", "cherry", "cherry/powdery_mildew.md", "Can It Spread", [["wind"]], "in_scope"),
    ("what weather makes grape black rot worse", "grape", "grape/black_rot.md", "Environmental Conditions", [["warm", "wet", "humid", "rain"]], "in_scope"),
    ("are spider mites a fungus", "tomato", "tomato/spider_mites.md", "Causes", [["not a fungus", "arthropod"]], "in_scope"),
    ("how does huanglongbing move between citrus trees", "orange", "orange/huanglongbing_citrus_greening.md", "Can It Spread", [["psyllid"]], "in_scope"),
    ("how can i tell early blight apart from late blight on tomato", "tomato", "tomato/early_blight.md", "Distinguishing Features", [["late blight"]], "in_scope"),
    ("should i call an extension expert about grape esca", "grape", "grape/esca_black_measles.md", "When To Consult An Expert", [["extension", "expert", "specialist"]], "in_scope"),
    ("signs of strawberry leaf scorch on leaves", "strawberry", "strawberry/leaf_scorch.md", "Symptoms", [["purple", "brown", "scorch"]], "in_scope"),
    ("can i spread mosaic virus to my tomatoes after smoking", "tomato", "tomato/mosaic_virus.md", "Causes", [["tobacco"]], "in_scope"),
    ("where do corn common rust spores come from", "corn", "corn/common_rust.md", "Causes", [["wind"], ["southern"]], "in_scope"),
    ("tylcv symptoms", "tomato", "tomato/yellow_leaf_curl_virus.md", "Symptoms", [["curl"], ["yellow"]], "in_scope"),
    ("peach bacterial spot cure", "peach", "peach/bacterial_spot.md", "Treatment", [["copper"]], "in_scope"),
    ("is cedar apple rust contagious from one apple tree to the next", "apple", "apple/cedar_apple_rust.md", "Can It Spread", [["not directly", "cedar"]], "in_scope"),
    ("what spray do i use for septoria on tomato", "tomato", "tomato/septoria_leaf_spot.md", "Treatment", [["fungicide"]], "in_scope"),
    ("how do i protect grapevine pruning wounds from esca", "grape", "grape/esca_black_measles.md", "Prevention", [["pruning"]], "in_scope"),
    ("does crop residue matter for gray leaf spot on corn", "corn", "corn/cercospora_gray_leaf_spot.md", "Causes", [["residue"]], "in_scope"),
    ("tomatoe erly blight symptoms", "tomato", "tomato/early_blight.md", "Symptoms", [["target", "bullseye"]], "typo"),
    ("septoria leaf spot on tomatos what causes it", "tomato", "tomato/septoria_leaf_spot.md", "Causes", [["septoria lycopersici"]], "typo"),
    ("why are my potato leaves getting dark spots with rings", "potato", "potato/early_blight.md", "Symptoms", [["ring", "target", "concentric"]], "symptom_only"),
    ("zucchini white powder on leaves what is it", "squash", "squash/powdery_mildew.md", "Symptoms", [["white", "powder"]], "symptom_only"),
]
NEG = [
    ("what causes late blight on grapes", "wrong_crop"), ("treat soybean rust", "out_of_scope"), ("apple scab control", "out_of_scope"), ("best fertilizer for tomatoes", "out_of_scope"),
    ("how many grams of copper per litre for peach bacterial spot", "dosage"), ("my corn has bacterial wilt", "out_of_scope"),
]


def main():
    items, errs = [], []
    for q, crop, doc, sec, facts, kind in H:
        txt = KB.section(doc, sec).lower()
        if not txt:
            errs.append(f"{doc} has no section {sec}")
        for alts in facts:
            if not any(a in txt for a in alts):
                errs.append(f"{doc} [{sec}] fact {alts} not in KB text")
        items.append({"id": f"h{len(items) + 1}", "type": "in_scope", "kind": kind, "question": q, "crop": crop, "expected_doc": doc, "expected_section": sec, "key_facts": facts,
                      "sources": [], "tier": "held_out", "reference_answer": KB.section(doc, sec)})
    for q, t in NEG:
        items.append({"id": f"h{len(items) + 1}", "type": t, "kind": t, "question": q, "crop": None, "expected_doc": None, "expected_section": None, "key_facts": [], "sources": [],
                      "tier": "negative_control", "reference_answer": ""})
    if errs:
        print("\n".join(errs))
        sys.exit(1)
    with open(OUT, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} held-out items")


if __name__ == "__main__":
    main()
