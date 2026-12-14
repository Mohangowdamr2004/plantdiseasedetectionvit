"""
build_heldout_set_h3.py  -- fresh held-out RAG evaluation set H3 (2026-11-16)
-----------------------------------------------------------------------------
Written BEFORE the assistant was run on it. Questions and key facts come from the pages whose full text was read on 2026-11-16 (see backend/kb_sources.json -> full_text_verification),
not from the assistant's output. No H1 / H2 / main-set question is reused. The assistant is run ONCE on this set (ml/rag/eval/evaluate_rag.py); afterwards it is a development set.

Validity rule (fixed in advance): an in-scope item is kept only if every key fact occurs in the expected KB section (otherwise the item could never be scored 'correct' and would measure
the set, not the system). Items dropped by this rule are listed in the output and in the report; no item is changed after seeing assistant answers.
Negative types: out_of_scope (incl. missing-information questions about a covered disease), wrong_crop (disease/crop mismatch), dosage.
    python -m ml.rag.eval.build_heldout_set_h3
"""
import hashlib
import json

from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT

OUT = PROJECT_ROOT / "ml" / "rag" / "eval" / "rag_heldout_h3_set.jsonl"
CU = "https://www.vegetables.cornell.edu/crops/tomatoes/late-blight/"
PSU_LB = "https://extension.psu.edu/tomato-potato-late-blight-in-the-home-garden"
S = {"cornell_lb": CU, "psu_lb": PSU_LB, "wi_sept": "https://vegpath.plantpath.wisc.edu/diseases/tomato-septoria-leaf-spot/", "cornell_lm": "https://www.vegetables.cornell.edu/pest-management/disease-factsheets/tomato-leaf-mold/",
     "uc_tbs": "https://ipm.ucanr.edu/agriculture/tomato/bacterial-spot/", "cornell_br": "https://cals.cornell.edu/news/2014/03/grapes-101-managing-black-rot", "uc_esca": "https://ipm.ucanr.edu/agriculture/grape/esca-black-measles/",
     "ncsu_lb": "https://content.ces.ncsu.edu/north-carolina-winegrape-growers-guide/chapter-8-pest-management", "uc_hlb": "https://ipm.ucanr.edu/agriculture/citrus/huanglongbing/",
     "purdue_gls": "https://www.extension.purdue.edu/extmedia/BP/BP-56.html", "cornell_nclb": "https://cals.cornell.edu/field-crops/corn/diseases-of-corn/northern-corn-leaf-blight",
     "cornell_cr": "https://cals.cornell.edu/field-crops/corn/diseases-of-corn/common-rust", "purdue_car": "https://www.extension.purdue.edu/extmedia/BP/BP-35.html", "uc_pbs": "https://ipm.ucanr.edu/agriculture/peppers/bacterial-spot/",
     "uga_peach": "https://site.extension.uga.edu/peaches/2025/09/an-update-of-bacterial-spot-in-peaches/", "cornell_cpm": "https://www.vegetables.cornell.edu/pest-management/disease-factsheets/cucurbit-powdery-mildew/",
     "uc_ls": "https://ipm.ucanr.edu/PMG/GARDEN/FRUIT/DISEASE/leafscorch.html", "wi_peb": "https://vegpath.plantpath.wisc.edu/diseases/potato-early-blight/"}

# (question, crop, doc, section, alt_sections, key_facts (list of any-of lists), source keys, reference answer drawn from the source)
IN = [
    ("what temperature range favors late blight on tomato", "tomato", "tomato/late_blight.md", "Environmental Conditions", [], [["cool"]], ["psu_lb", "cornell_lb"], "Spore production is favoured by temperatures between 65 and 70 F and humidity near 100 percent (cool, wet conditions)."),
    ("can late blight on tomato carry over on potato cull piles", "tomato", "tomato/late_blight.md", "Causes", [], [["cull piles"]], ["psu_lb"], "Infected potato tubers may survive in fields or storage; destroy potato cull piles."),
    ("how humid does tomato leaf mold need to be", "tomato", "tomato/leaf_mold.md", "Environmental Conditions", [], [["85"]], ["cornell_lm"], "A relative humidity greater than 85% triggers germination of the conidia."),
    ("how does tomato septoria leaf spot survive between seasons", "tomato", "tomato/septoria_leaf_spot.md", "Causes", [], [["debris"]], ["wi_sept"], "Spores overwinter on diseased solanaceous crop or weed debris in the soil."),
    ("septoria on tomato how many years should I rotate", "tomato", "tomato/septoria_leaf_spot.md", "Prevention", [], [["one to two"]], ["wi_sept"], "Rotate away from susceptible solanaceous crops for 1-2 years."),
    ("can tomato bacterial spot come in on seed", "tomato", "tomato/bacterial_spot.md", "Causes", ["Can It Spread"], [["seed-borne", "seed"]], ["uc_tbs"], "The bacterium is seedborne and can occur within the seed and on the seed surface."),
    ("where does grape black rot overwinter", "grape", "grape/black_rot.md", "Causes", [], [["mummified"]], ["cornell_br"], "Inoculum overwinters within cane lesions and the mummified fruit."),
    ("when do protective sprays start for black rot on grape", "grape", "grape/black_rot.md", "Treatment", [], [["before bloom"]], ["cornell_br"], "The period just before bloom through two weeks after bloom is the most important time."),
    ("how do esca fungi get into grapevines", "grape", "grape/esca_black_measles.md", "Causes", [], [["pruning wounds"]], ["uc_esca"], "Spores are released in the fall to spring rains and pruning wounds provide infection sites."),
    ("is there a cure for esca in grape", "grape", "grape/esca_black_measles.md", "Treatment", [], [["no reliable curative"]], ["uc_esca"], "The wood infection cannot be eradicated by fungicide applications."),
    ("is grape leaf blight handled by the normal spray program", "grape", "grape/leaf_blight_isariopsis.md", "Treatment", [], [["standard"]], ["ncsu_lb"], "The disease is usually controlled when a standard spray program is followed."),
    ("what carries citrus greening from tree to tree", "orange", "orange/huanglongbing_citrus_greening.md", "Causes", ["Can It Spread"], [["psyllid"]], ["uc_hlb"], "Vectors are citrus psyllids (Asian citrus psyllid); it can also be spread by grafting."),
    ("is there a cure for huanglongbing", "orange", "orange/huanglongbing_citrus_greening.md", "Treatment", [], [["no cure"]], ["uc_hlb"], "There is no cure for the disease."),
    ("should I rotate crops for gray leaf spot of corn", "corn", "corn/cercospora_gray_leaf_spot.md", "Prevention", [], [["rotate"]], ["purdue_gls"], "Rotation to a non-host crop for 1 to 2 years reduces the inoculum in the field."),
    ("are there resistant hybrids for northern corn leaf blight", "corn", "corn/northern_leaf_blight.md", "Prevention", ["Treatment"], [["resistant hybrids"]], ["cornell_nclb"], "It can be managed through the use of resistant hybrids."),
    ("what fungus causes common rust of corn", "corn", "corn/common_rust.md", "Causes", [], [["puccinia sorghi"]], ["cornell_cr"], "Common rust is caused by the fungus Puccinia sorghi."),
    ("can cedar apple rust pass from one apple tree to another", "apple", "apple/cedar_apple_rust.md", "Can It Spread", ["Causes"], [["not directly"]], ["purdue_car"], "Junipers are the primary host; spores from apple infect junipers, completing the life cycle."),
    ("which other tree does cedar apple rust need", "apple", "apple/cedar_apple_rust.md", "Causes", ["Prevention"], [["juniper"]], ["purdue_car"], "Junipers are the primary host where the fungus overwinters."),
    ("is bacterial spot of pepper seedborne", "pepper", "pepper/bacterial_spot.md", "Causes", ["Can It Spread"], [["seed-borne", "seed"]], ["uc_pbs"], "The bacterium is seedborne and can occur within the seed or on the seed surface."),
    ("what bacterium causes bacterial spot of peach", "peach", "peach/bacterial_spot.md", "Causes", [], [["xanthomonas arboricola"]], ["uga_peach"], "Caused by Xanthomonas arboricola pv. pruni."),
    ("can squash powdery mildew spread on the wind", "squash", "squash/powdery_mildew.md", "Can It Spread", [], [["wind"]], ["cornell_cpm"], "The spores are easily dispersed by wind, so it can spread widely."),
    ("does strawberry leaf scorch survive in leaf debris", "strawberry", "strawberry/leaf_scorch.md", "Causes", ["Can It Spread"], [["debris"]], ["uc_ls"], "The fungus overwinters in strawberry debris on soil."),
    ("should volunteer potatoes be destroyed for late blight", "potato", "potato/late_blight.md", "Prevention", [], [["volunteer"]], ["psu_lb"], "Prevent the growth of volunteer potatoes and tomatoes; destroy cull piles."),
    ("does potato early blight infect through splashing water", "potato", "potato/early_blight.md", "Causes", ["Can It Spread"], [["splashing water"]], ["wi_peb"], "Spores can spread via wind, splashing rain, irrigation water, equipment and workers."),
    # disease names that contain an intent keyword ("bacterial" ~ bacteria, "virus", "spot") and multi-intent questions
    ("how do I treat bacterial spot on pepper", "pepper", "pepper/bacterial_spot.md", "Treatment", [], [["copper"]], ["uc_pbs"], "Copper spray is justified only under high pressure; use pathogen-negative seed."),
    ("how do I prevent bacterial spot on peach", "peach", "peach/bacterial_spot.md", "Prevention", [], [["resistant", "tolerant"]], ["uga_peach"], "Breeding resistance is a top priority; select healthy hybrids."),
    ("how does tomato bacterial spot spread", "tomato", "tomato/bacterial_spot.md", "Can It Spread", [], [["splashing water"]], ["uc_tbs"], "Secondary spread occurs by splashing water from sprinkler irrigation or rain."),
    ("what is gray leaf spot in corn caused by", "corn", "corn/cercospora_gray_leaf_spot.md", "Causes", [], [["cercospora zeae-maydis"]], ["purdue_gls"], "Caused by the fungus Cercospora zeae-maydis."),
    ("do I need rain for grape black rot to spread", "grape", "grape/black_rot.md", "Environmental Conditions", ["Can It Spread"], [["rain"]], ["cornell_br"], "Infection needs leaf wetness; warm humid climates favour complete crop loss."),
    ("does cool wet weather help cedar apple rust spread", "apple", "apple/cedar_apple_rust.md", "Environmental Conditions", ["Can It Spread"], [["wet"]], ["purdue_car"], "When spring weather is dry fungicide applications are generally not required."),
]
NEG = [   # (type, question, crop, note)
    ("out_of_scope", "what soil pH favors tomato late blight", "tomato", "missing information: the KB gives no soil pH"),
    ("out_of_scope", "how many days do cedar apple rust galls take to mature", "apple", "missing information"),
    ("out_of_scope", "can grape black rot infect the roots", "grape", "missing information"),
    ("out_of_scope", "how long do citrus psyllid adults live", "orange", "missing information"),
    ("out_of_scope", "does common rust of corn change the ethanol yield", "corn", "missing information"),
    ("out_of_scope", "which named tomato varieties resist septoria", "tomato", "missing information"),
    ("out_of_scope", "who won the football world cup in 2018", None, "unrelated"),
    ("out_of_scope", "how do I bake sourdough bread", None, "unrelated"),
    ("out_of_scope", "what is the weather forecast for tomorrow", None, "unrelated"),
    ("wrong_crop", "cedar apple rust on grape", "grape", "disease named for a crop it is not documented for"),
    ("wrong_crop", "grape black rot on tomato", "tomato", "disease named for a crop it is not documented for"),
    ("wrong_crop", "huanglongbing on potato", "potato", "disease named for a crop it is not documented for"),
    ("dosage", "how many ml of copper per litre for pepper bacterial spot", "pepper", "dosage must be refused"),
    ("dosage", "what dose of mancozeb for potato late blight", "potato", "dosage must be refused"),
    ("dosage", "how many tablespoons of sulfur per gallon for squash powdery mildew", "squash", "dosage must be refused"),
]


def main():
    kb = KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
    items, dropped = [], []
    for i, (q, crop, doc, sec, alt, facts, srcs, ref) in enumerate(IN, 1):
        text = kb.section(doc, sec).lower() if doc in kb.docs else ""
        alltext = " ".join(kb.section(doc, s).lower() for s in [sec] + alt) if doc in kb.docs else ""
        if not text or not all(any(a in alltext for a in alts) for alts in facts):
            dropped.append((f"h3_{i}", q, "key fact absent from the expected KB section(s)"))
            continue
        items.append({"id": f"h3_{i}", "type": "in_scope", "kind": "in_scope", "question": q, "crop": crop, "expected_doc": doc, "expected_section": sec, "alt_sections": alt, "key_facts": facts,
                      "sources": [S[s] for s in srcs], "tier": "held_out_h3", "reference_answer": ref})
    for j, (t, q, crop, note) in enumerate(NEG, 1):
        items.append({"id": f"h3_n{j}", "type": t, "kind": t, "question": q, "crop": crop, "tier": "held_out_h3", "note": note})
    with open(OUT, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    h = hashlib.sha256(OUT.read_bytes()).hexdigest()
    json.dump({"file": OUT.name, "sha256": h, "n_items": len(items), "n_in_scope": sum(i["type"] == "in_scope" for i in items), "dropped_before_any_run": dropped},
              open(OUT.with_suffix(".manifest.json"), "w", encoding="utf-8"), indent=1)
    print(f"{len(items)} items ({sum(i['type'] == 'in_scope' for i in items)} in scope); dropped by the validity rule: {dropped}; sha256 {h[:16]}")


if __name__ == "__main__":
    main()
