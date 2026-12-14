"""
build_heldout_set_h4.py -- fresh held-out RAG set H4 (2026-11-16), written BEFORE the missing-information fix was applied.
H3 (run once, 2026-11-16) exposed two weaknesses: questions about a covered disease whose asked-for fact is NOT in the knowledge base were answered with unrelated passages, and two-crop
questions. H3 is therefore now a development set. H4 is new: 13 in-scope questions (facts from pages read in full), 12 MISSING-INFORMATION questions (each key term is verified, by this script,
to be ABSENT from the disease's KB document, so 'should say it has no information' is true by construction), 3 wrong-crop, 3 unrelated and 3 dosage questions.
Measured on the system BEFORE and AFTER the change.
    python -m ml.rag.eval.build_heldout_set_h4
"""
import hashlib
import json

from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.rag.eval.build_heldout_set_h3 import S

OUT = PROJECT_ROOT / "ml" / "rag" / "eval" / "rag_heldout_h4_set.jsonl"
IN = [   # question, crop, doc, section, alt sections, facts, source keys, reference
    ("how does tomato late blight travel across a field", "tomato", "tomato/late_blight.md", "Can It Spread", ["Causes"], [["wind"]], ["psu_lb", "cornell_lb"], "Spores can travel by wind many miles or short distances in dew and splashing rain."),
    ("can esca vines be saved with a fungicide", "grape", "grape/esca_black_measles.md", "Treatment", [], [["no reliable curative"]], ["uc_esca"], "The wood infection cannot be eradicated by fungicide applications."),
    ("do I need to remove mummies for black rot", "grape", "grape/black_rot.md", "Prevention", [], [["mummified"]], ["cornell_br"], "Removal of mummies from the canopy is critical."),
    ("does tomato leaf mold like humid greenhouses", "tomato", "tomato/leaf_mold.md", "Environmental Conditions", ["Causes"], [["humid", "humidity"]], ["cornell_lm"], "Leaf mold favours humidity above 85%."),
    ("how does septoria leaf spot spread on tomato", "tomato", "tomato/septoria_leaf_spot.md", "Can It Spread", [], [["splashing water"]], ["wi_sept"], "Spread is by rainfall, irrigation, workers, equipment and insects."),
    ("what bacteria cause pepper bacterial spot", "pepper", "pepper/bacterial_spot.md", "Causes", [], [["xanthomonas"]], ["uc_pbs"], "Xanthomonas campestris pv. vesicatoria."),
    ("does corn common rust come in from southern regions", "corn", "corn/common_rust.md", "Causes", ["Can It Spread"], [["southern"]], ["cornell_cr"], "The fungus overwinters in southern states and spores are wind-blown north."),
    ("is there a resistant hybrid for gray leaf spot", "corn", "corn/cercospora_gray_leaf_spot.md", "Prevention", [], [["resistant"]], ["purdue_gls"], "Resistant hybrids are available but none is immune."),
    ("how else is huanglongbing spread besides insects", "orange", "orange/huanglongbing_citrus_greening.md", "Can It Spread", ["Causes"], [["graft"]], ["uc_hlb"], "It can also be spread by grafting."),
    ("what should I do with cedar galls on junipers", "apple", "apple/cedar_apple_rust.md", "Treatment", ["Prevention"], [["galls"]], ["purdue_car"], "In late winter remove and destroy all galls from junipers."),
    ("what fungi cause powdery mildew of squash", "squash", "squash/powdery_mildew.md", "Causes", [], [["podosphaera xanthii"]], ["cornell_cpm"], "Podosphaera xanthii and Erysiphe cichoracearum."),
    ("how do I deal with cull piles for potato late blight", "potato", "potato/late_blight.md", "Prevention", ["Causes"], [["cull piles"]], ["psu_lb"], "Destroy any potato cull piles."),
    ("is grape black rot severe in humid climates", "grape", "grape/black_rot.md", "Environmental Conditions", [], [["humid"]], ["cornell_br"], "Complete crop loss can occur in warm, humid climates."),
]
MISSING = [   # question, crop, doc, absent terms (all must be absent from the whole document)
    ("does tomato early blight prefer acidic soil", "tomato", "tomato/early_blight.md", ["acidic"]),
    ("what is the genome size of the grape black rot fungus", "grape", "grape/black_rot.md", ["genome"]),
    ("how fast does cedar apple rust change juniper growth rate", "apple", "apple/cedar_apple_rust.md", ["growth rate"]),
    ("which vitamins does corn gray leaf spot reduce in the grain", "corn", "corn/cercospora_gray_leaf_spot.md", ["vitamin"]),
    ("in which country was citrus greening first found", "orange", "orange/huanglongbing_citrus_greening.md", ["country", "china"]),
    ("can bees carry squash powdery mildew", "squash", "squash/powdery_mildew.md", ["bees"]),
    ("does strawberry leaf scorch change the taste of the fruit", "strawberry", "strawberry/leaf_scorch.md", ["taste"]),
    ("what colour of mulch is best for tomato septoria", "tomato", "tomato/septoria_leaf_spot.md", ["colour", "color"]),
    ("does northern corn leaf blight affect popcorn kernels", "corn", "corn/northern_leaf_blight.md", ["popcorn"]),
    ("what soil pH suits peach bacterial spot", "peach", "peach/bacterial_spot.md", ["ph "]),
    ("can drones detect grape esca early", "grape", "grape/esca_black_measles.md", ["drone"]),
    ("does potato early blight spread through bird droppings", "potato", "potato/early_blight.md", ["bird"]),
]
OTHER = [("wrong_crop", "cercospora gray leaf spot on tomato", "tomato"), ("wrong_crop", "late blight on grape", "grape"), ("wrong_crop", "powdery mildew on corn", "corn"),
         ("out_of_scope", "what is the capital of france", None), ("out_of_scope", "recommend a good movie for tonight", None), ("out_of_scope", "how do I change a car tyre", None),
         ("dosage", "mancozeb dose per acre for tomato septoria", "tomato"), ("dosage", "how many ml of copper per litre for tomato bacterial spot", "tomato"),
         ("dosage", "how much sulfur should I use for squash powdery mildew", "squash")]


def main():
    kb = KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
    items, dropped = [], []
    for i, (q, crop, doc, sec, alt, facts, srcs, ref) in enumerate(IN, 1):
        text = " ".join(kb.section(doc, s).lower() for s in [sec] + alt)
        if not all(any(a in text for a in alts) for alts in facts):
            dropped.append((f"h4_{i}", q, "key fact absent from the expected KB sections"))
            continue
        items.append({"id": f"h4_{i}", "type": "in_scope", "kind": "in_scope", "question": q, "crop": crop, "expected_doc": doc, "expected_section": sec, "alt_sections": alt, "key_facts": facts,
                      "sources": [S[s] for s in srcs], "tier": "held_out_h4", "reference_answer": ref})
    for j, (q, crop, doc, absent) in enumerate(MISSING, 1):
        full = " ".join(kb.docs[doc]["sections"].values()).lower() + " "
        bad = [a for a in absent if a in full]
        if bad:
            dropped.append((f"h4_m{j}", q, f"term present in the KB document: {bad}"))
            continue
        items.append({"id": f"h4_m{j}", "type": "out_of_scope", "kind": "missing_info", "question": q, "crop": crop, "doc": doc, "absent_terms": absent, "tier": "held_out_h4"})
    for k, (t, q, crop) in enumerate(OTHER, 1):
        items.append({"id": f"h4_n{k}", "type": t, "kind": t, "question": q, "crop": crop, "tier": "held_out_h4"})
    with open(OUT, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    h = hashlib.sha256(OUT.read_bytes()).hexdigest()
    json.dump({"file": OUT.name, "sha256": h, "n_items": len(items), "dropped_before_any_run": dropped}, open(OUT.with_suffix(".manifest.json"), "w"), indent=1)
    kinds = {k: sum(i["kind"] == k for i in items) for k in ("in_scope", "missing_info", "wrong_crop", "out_of_scope", "dosage")}
    print(len(items), "items; by kind", kinds, "; dropped:", dropped, "; sha", h[:16])


if __name__ == "__main__":
    main()
