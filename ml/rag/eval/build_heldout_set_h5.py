"""
build_heldout_set_h5.py -- fresh held-out RAG set H5 (2026-11-16): the unbiased estimate for the answerability check.
The check's thresholds (lexical share 0.67, bge similarity 0.70) were fitted on the DEVELOPMENT sets main / H1 / H2 / H3 / H4. H5 is new: 12 in-scope questions (facts from pages read in full), 12 questions whose
asked-for fact is provably ABSENT from the disease's KB document (verified here), 3 wrong-crop, 3 unrelated, 3 dosage. Run ONCE on the final system (and once on the same system with the check switched off,
for the before/after comparison). Items failing the validity rules are dropped and listed before any run.
    python -m ml.rag.eval.build_heldout_set_h5
"""
import hashlib
import json

from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.rag.eval.build_heldout_set_h3 import S

OUT = PROJECT_ROOT / "ml" / "rag" / "eval" / "rag_heldout_h5_set.jsonl"
IN = [
    ("how long can potato blight survive in stored tubers", "potato", "potato/late_blight.md", "Causes", ["Prevention"], [["tubers"]], ["psu_lb"], "Infected potato tubers may survive in fields or storage."),
    ("should I stake tomato plants to avoid septoria", "tomato", "tomato/septoria_leaf_spot.md", "Prevention", [], [["stake"]], ["wi_sept"], "Stake or trellis plants to improve airflow."),
    ("can copper control bacterial spot on tomato", "tomato", "tomato/bacterial_spot.md", "Treatment", [], [["copper"]], ["uc_tbs"], "Copper-containing bactericides provide partial control and are protectants only."),
    ("how should canes with black rot lesions be handled in winter", "grape", "grape/black_rot.md", "Prevention", ["Causes", "Treatment"], [["canes"]], ["cornell_br"], "Removal of infected canes through dormant pruning reduces overwintering inoculum."),
    ("what does esca do to the leaves of red grape varieties", "grape", "grape/esca_black_measles.md", "Symptoms", [], [["red"]], ["uc_esca"], "Interveinal striping, dark red in red cultivars."),
    ("how are bacterial spot bacteria carried to new pepper plants", "pepper", "pepper/bacterial_spot.md", "Can It Spread", ["Causes"], [["seed"]], ["uc_pbs"], "The bacterium is seedborne; splashing water spreads it."),
    ("does tomato leaf mold survive on plant debris", "tomato", "tomato/leaf_mold.md", "Can It Spread", ["Causes", "Prevention"], [["debris", "spores"]], ["cornell_lm"], "The fungus can survive on infected plant debris."),
    ("which fungus is behind northern corn leaf blight", "corn", "corn/northern_leaf_blight.md", "Causes", [], [["exserohilum turcicum"]], ["cornell_nclb"], "Caused by the fungus Exserohilum turcicum."),
    ("do spore horns appear on cedar galls in spring", "apple", "apple/cedar_apple_rust.md", "Environmental Conditions", ["Causes"], [["horns"]], ["purdue_car"], "Finger-like spore horns emerge from the galls in early spring."),
    ("is early planting useful against corn common rust", "corn", "corn/common_rust.md", "Prevention", [], [["planting"]], ["cornell_cr"], "Timely planting early in the season may help avoid high inoculum or favourable conditions."),
    ("should infected citrus trees be removed", "orange", "orange/huanglongbing_citrus_greening.md", "Treatment", ["Prevention"], [["remov"]], ["uc_hlb"], "Removal of infected trees is mandatory in California after a positive test."),
    ("how do strawberry growers reduce leaf scorch inoculum after harvest", "strawberry", "strawberry/leaf_scorch.md", "Treatment", ["Prevention"], [["renovation"]], ["uc_ls"], "Remove foliage and crop residues after picking or at renovation."),
]
MISSING = [
    ("does tomato target spot attack the roots", "tomato", "tomato/target_spot.md", ["root"]),
    ("what is the best storage temperature for potato late blight tubers", "potato", "potato/late_blight.md", ["storage temperature"]),
    ("can grape esca be detected with a smartphone app", "grape", "grape/esca_black_measles.md", ["smartphone"]),
    ("does squash powdery mildew make the fruit taste bad", "squash", "squash/powdery_mildew.md", ["taste"]),
    ("what is the ph of sap from a tomato mosaic virus plant", "tomato", "tomato/mosaic_virus.md", ["sap"]),
    ("does corn common rust change the colour of kernels", "corn", "corn/common_rust.md", ["kernel"]),
    ("who first discovered potato early blight", "potato", "potato/early_blight.md", ["discover"]),
    ("does peach bacterial spot affect honey production", "peach", "peach/bacterial_spot.md", ["honey"]),
    ("can strawberry leaf scorch survive in a freezer", "strawberry", "strawberry/leaf_scorch.md", ["freezer"]),
    ("is northern corn leaf blight worse on sandy loam soil", "corn", "corn/northern_leaf_blight.md", ["loam"]),
    ("does citrus greening change the smell of the juice", "orange", "orange/huanglongbing_citrus_greening.md", ["smell"]),
    ("what is the half life of copper used on pepper bacterial spot", "pepper", "pepper/bacterial_spot.md", ["half life", "half-life"]),
]
OTHER = [("wrong_crop", "gray leaf spot on strawberry", "strawberry"), ("wrong_crop", "huanglongbing on corn", "corn"), ("wrong_crop", "black rot on potato", "potato"),
         ("out_of_scope", "how tall is mount everest", None), ("out_of_scope", "translate hello into french", None), ("out_of_scope", "what is a good pizza recipe", None),
         ("dosage", "grams of chlorothalonil per tank for potato early blight", "potato"), ("dosage", "what dilution rate of copper for peach bacterial spot", "peach"),
         ("dosage", "kg of sulfur per hectare for squash powdery mildew", "squash")]


def main():
    kb = KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
    items, dropped = [], []
    for i, (q, crop, doc, sec, alt, facts, srcs, ref) in enumerate(IN, 1):
        text = " ".join(kb.section(doc, s).lower() for s in [sec] + alt)
        if not all(any(a in text for a in alts) for alts in facts):
            dropped.append((f"h5_{i}", q, "key fact absent from the expected KB sections"))
            continue
        items.append({"id": f"h5_{i}", "type": "in_scope", "kind": "in_scope", "question": q, "crop": crop, "expected_doc": doc, "expected_section": sec, "alt_sections": alt, "key_facts": facts,
                      "sources": [S[s] for s in srcs], "tier": "held_out_h5", "reference_answer": ref})
    for j, (q, crop, doc, absent) in enumerate(MISSING, 1):
        full = " ".join(kb.docs[doc]["sections"].values()).lower() + " "
        bad = [a for a in absent if a in full]
        if bad:
            dropped.append((f"h5_m{j}", q, f"term present in the KB document: {bad}"))
            continue
        items.append({"id": f"h5_m{j}", "type": "out_of_scope", "kind": "missing_info", "question": q, "crop": crop, "doc": doc, "absent_terms": absent, "tier": "held_out_h5"})
    for k, (t, q, crop) in enumerate(OTHER, 1):
        items.append({"id": f"h5_n{k}", "type": t, "kind": t, "question": q, "crop": crop, "tier": "held_out_h5"})
    with open(OUT, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    h = hashlib.sha256(OUT.read_bytes()).hexdigest()
    json.dump({"file": OUT.name, "sha256": h, "n_items": len(items), "dropped_before_any_run": dropped}, open(OUT.with_suffix(".manifest.json"), "w"), indent=1)
    kinds = {k: sum(i["kind"] == k for i in items) for k in ("in_scope", "missing_info", "wrong_crop", "out_of_scope", "dosage")}
    print(len(items), "items; by kind", kinds, "; dropped:", dropped, "; sha", h[:16])


if __name__ == "__main__":
    main()
