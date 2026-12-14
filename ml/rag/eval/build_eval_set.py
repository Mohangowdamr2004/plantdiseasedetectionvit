"""
build_eval_set.py (Phase 4)
---------------------------
Builds ml/rag/eval/rag_eval_set.jsonl: agricultural questions with reference facts and authoritative sources, plus negative controls.

How the reference was made (be precise about what this is and is not):
  * `sources`   extension / university pages located by web search on 2026-11-15 (publisher, URL, the claim each supports). The support statement comes from the search-result summary of the page
                (and the page title); the full text of every page was NOT read. `verification` says so. Where no authoritative page was found for a disease, `sources` is empty and the item is
                tagged `kb_only` -- it still tests retrieval but NOT factual correctness against an external source.
  * `key_facts` short phrases (alternatives per fact) that a correct answer must contain. Each fact was chosen so that it is (a) stated by the cited source and (b) present in the knowledge-base section
                that the question targets. (b) is machine-asserted below; (a) is the author's judgement, not an independent expert review.
  * negative controls: wrong crop/disease combinations (must be refused, never answered with another crop's text), out-of-scope questions (must fall back) and dosage requests (must not produce rates).

    python -m ml.rag.eval.build_eval_set
"""
import json
import sys

from backend.services.knowledge_base import KnowledgeBase
from ml.common.plantvillage_data import PROJECT_ROOT

KB = KnowledgeBase(PROJECT_ROOT / "legacy_flask_app" / "knowledge_base")
OUT = PROJECT_ROOT / "ml" / "rag" / "eval" / "rag_eval_set.jsonl"
VER = "search-result summary of the page read 2026-11-15; full text not read"


def S(pub, title, url, supports):
    return {"publisher": pub, "title": title, "url": url, "supports": supports, "accessed": "2026-11-15", "verification": VER}


# doc_key -> (crop, disease display name used in questions, sources, [(aspect section, question, [facts as alternatives])])
SPEC = {
    "tomato/early_blight.md": ("tomato", "early blight", [
        S("University of Minnesota Extension", "Early blight in tomato and potato", "https://extension.umn.edu/disease-management/early-blight-tomato-and-potato", "Alternaria; lesions start on older lower leaves; yellow halo; concentric rings"),
        S("University of Maryland Extension", "Early Blight of Tomatoes", "https://extension.umd.edu/resource/early-blight-tomatoes", "mulch against soil splash; spacing for air circulation; fungicide at first symptoms")],
     [("Symptoms", "What do tomato early blight symptoms look like?", [["target", "bullseye"], ["lower", "older"]]),
      ("Causes", "What causes tomato early blight?", [["alternaria solani"], ["debris", "soil"]]),
      ("Prevention", "How can I prevent early blight in my tomatoes?", [["rotate", "rotation"], ["mulch"]]),
      ("Treatment", "How do I treat tomato early blight?", [["fungicide"], ["first symptoms", "preventively"]])]),
    "tomato/late_blight.md": ("tomato", "late blight", [
        S("Cornell Vegetable Program", "Late Blight (tomato)", "https://www.vegetables.cornell.edu/crops/tomatoes/late-blight/", "water-soaked lesions, white sporulation in humid conditions; remove affected plants"),
        S("Penn State Extension", "Tomato-Potato Late Blight in the Home Garden", "https://extension.psu.edu/tomato-potato-late-blight-in-the-home-garden", "rapid defoliation; no variety has complete resistance"),
        S("University of Maryland Extension", "Late Blight of Tomato and Potato", "https://extension.umd.edu/resource/late-blight-tomato-and-potato", "cannot be cured once symptoms are seen; transplants / seed potatoes can bring it in")],
     [("Causes", "What causes late blight of tomato?", [["phytophthora infestans"], ["potato"]]),
      ("Environmental Conditions", "What weather favors tomato late blight?", [["cool"], ["moist", "humidity"]]),
      ("Treatment", "How do I treat tomato late blight?", [["preventive"], ["remov"]]),
      ("Can It Spread", "Does tomato late blight spread to other plants?", [["wind", "windborne"], ["days", "readily", "regions"]])]),
    "tomato/septoria_leaf_spot.md": ("tomato", "septoria leaf spot", [
        S("University of Wisconsin-Madison Plant Pathology", "Tomato Septoria Leaf Spot", "https://vegpath.plantpath.wisc.edu/diseases/tomato-septoria-leaf-spot/", "small round tan-gray spots with dark margins and black fruiting bodies; lower leaves first; humidity and wet conditions"),
        S("University of Maryland Extension", "Septoria Leaf Spot of Tomatoes", "https://extension.umd.edu/resource/septoria-leaf-spot-tomatoes", "fungicide early; spacing; remove infected leaves")],
     [("Symptoms", "What are the symptoms of septoria leaf spot on tomato?", [["small"], ["dark border", "tan"]]),
      ("Causes", "What causes septoria leaf spot in tomatoes?", [["septoria lycopersici"]]),
      ("Treatment", "How do I treat septoria leaf spot on tomato?", [["fungicide"], ["lower leaves", "remov"]])]),
    "tomato/leaf_mold.md": ("tomato", "leaf mold", [
        S("University of Minnesota Extension", "Tomato leaf mold", "https://extension.umn.edu/disease-management/tomato-leaf-mold", "humidity above 85%; scout in humid periods"),
        S("Cornell Vegetable Program", "Tomato Leaf Mold", "https://www.vegetables.cornell.edu/pest-management/disease-factsheets/tomato-leaf-mold/", "relative humidity >85% triggers conidia germination; remove diseased plants in greenhouse"),
        S("Penn State Extension", "Managing Leaf Mold in High Tunnels", "https://extension.psu.edu/managing-leaf-mold-in-high-tunnels", "reduce canopy humidity; Passalora fulva; fungicides must be coupled with cultural practice")],
     [("Causes", "What causes tomato leaf mold?", [["passalora fulva", "cladosporium fulvum"]]),
      ("Environmental Conditions", "What conditions favor tomato leaf mold?", [["humidity"], ["85"]]),
      ("Treatment", "How do I manage leaf mold in tomatoes?", [["ventilation", "humidity"], ["fungicide"]])]),
    "tomato/bacterial_spot.md": ("tomato", "bacterial spot", [
        S("UC IPM", "Bacterial Spot / Tomato", "https://ipm.ucanr.edu/agriculture/tomato/bacterial-spot/", "seedborne; copper is a protectant only; copper resistance known"),
        S("University of Minnesota Extension", "Bacterial spot of tomato and pepper", "https://extension.umn.edu/disease-management/bacterial-spot-tomato-and-pepper", "Xanthomonas; seed and transplants; splashing water"),
        S("UF/IFAS EDIS", "PP353 Integrated Management of Bacterial Spot on Tomato in Florida", "https://edis.ifas.ufl.edu/publication/pp353", "copper provides only partial management")],
     [("Causes", "What causes bacterial spot on tomato?", [["xanthomonas"], ["seed"]]),
      ("Treatment", "How do I treat bacterial spot on tomatoes?", [["copper"], ["no cure"]])]),
    "tomato/target_spot.md": ("tomato", "target spot", [
        S("UF/IFAS EDIS", "PP351 Target Spot of Tomato in Florida", "https://edis.ifas.ufl.edu/pp351", "Corynespora cassiicola; early lesions resemble bacterial spot; fungicide is the main control")],
     [("Causes", "What causes target spot of tomato?", [["corynespora cassiicola"]]),
      ("Distinguishing Features", "How do I tell tomato target spot from early blight?", [["early blight"]]),
      ("Treatment", "How do I treat tomato target spot?", [["fungicide"]])]),
    "tomato/spider_mites.md": ("tomato", "spider mites", [], [  # no tomato-specific extension page found -> kb_only
        ("Causes", "What causes spider mite damage on tomato?", [["tetranychus urticae"], ["not a fungus", "arthropod"]]),
        ("Environmental Conditions", "What conditions favor spider mites on tomato?", [["hot"], ["dry"]]),
        ("Treatment", "How do I control spider mites on tomato?", [["predatory mites", "miticide", "soap"]])]),
    "tomato/mosaic_virus.md": ("tomato", "mosaic virus", [
        S("University of Minnesota Extension", "Tomato viruses (tomato mosaic virus and tobacco mosaic virus)", "https://extension.umn.edu/diseases/tomato-mosaic-virus-and-tobacco-mosaic-virus", "mechanical / seed transmission; sanitation; pull up infected plants"),
        S("Penn State Extension", "Tobacco Mosaic Virus (TMV)", "https://extension.psu.edu/tobacco-mosaic-virus-tmv", "wash hands and tools; tobacco products can carry it")],
     [("Can It Spread", "How does tomato mosaic virus spread?", [["mechanical contact", "hands"], ["insects", "debris"]]),   # re-specified after run 1 (it targeted 'Causes')
      ("Causes", "What causes tomato mosaic virus?", [["tobacco mosaic virus", "tomato mosaic virus"], ["tobacco"]]),
      ("Treatment", "Can tomato mosaic virus be cured?", [["no cure"], ["sanitation"]])]),
    "tomato/yellow_leaf_curl_virus.md": ("tomato", "yellow leaf curl virus", [
        S("UC IPM", "Tomato yellow leaf curl (foliar symptoms are the most diagnostic; whitefly-transmitted)", "https://ipm.ucanr.edu/legacy_assets/pdf/pmg/tombrochure04notrifold.pdf", "whitefly vector; leaf yellowing and upward curl; stunting")],
     [("Causes", "What causes tomato yellow leaf curl virus?", [["whitefly"], ["bemisia tabaci"]]),
      ("Treatment", "How do I manage tomato yellow leaf curl virus?", [["no cure"], ["whitefl"]])]),   # 'whitefl' matches whitefly / whiteflies (run-1 fix)
    "apple/cedar_apple_rust.md": ("apple", "cedar apple rust", [
        S("Penn State Extension", "Pome Fruit Disease - Rust", "https://extension.psu.edu/pome-fruit-disease-rust", "spore discharge from about pink stage; protectant timing; too late once lesions are visible"),
        S("University of Minnesota Extension", "Cedar-apple rust and related rust diseases", "https://extension.umn.edu/plant-diseases/cedar-apple-rust", "alternate host cycle (juniper / cedar and apple)"),
        S("Purdue Extension", "Cedar Apple and Related Rusts", "https://www.extension.purdue.edu/extmedia/BP/BP-35.html", "generally does not warrant fungicide in landscapes; chronic cases may")],
     [("Causes", "What causes cedar apple rust?", [["gymnosporangium"], ["juniper", "cedar"]]),
      ("Symptoms", "What does cedar apple rust look like on apple leaves?", [["yellow"], ["orange"]]),
      ("Can It Spread", "Does cedar apple rust spread from apple to apple?", [["not directly", "cannot spread apple-to-apple", "not directly apple-to-apple"], ["cedar"]]),
      ("Treatment", "How do I treat cedar apple rust on apples?", [["fungicide"], ["cedar galls"]])]),
    "grape/esca_black_measles.md": ("grape", "esca", [
        S("UC IPM", "Esca (Black Measles) / Grape", "https://ipm.ucanr.edu/agriculture/grape/esca-black-measles/", "infection through pruning wounds; wound protection; no curative control"),
        S("eXtension Grapes", "Grapevine Measles", "https://grapes.extension.org/grapevine-measles/", "no effective curative management; wound protection")],
     [("Symptoms", "What are the symptoms of grape esca (black measles)?", [["tiger-stripe", "tiger stripe"]]),
      ("Causes", "What causes esca in grapevines?", [["phaeomoniella", "phaeoacremonium"], ["pruning wounds"]]),
      ("Treatment", "Is there a cure for grape esca?", [["no reliable curative", "no cure", "no reliable"], ["pruning wounds", "wounds"]])]),
    "grape/black_rot.md": ("grape", "black rot", [
        S("Penn State Extension", "Grape Disease - Black Rot", "https://extension.psu.edu/grape-disease-black-rot", "berries susceptible ~6 weeks after bloom; mummies; protectant fungicides"),
        S("eXtension Grapes", "Black Rot of Grapes", "https://grapes.extension.org/black-rot-of-grapes/", "overwinters in mummies; spray from just before bloom"),
        S("Cornell CALS", "Grapes 101: Managing Black Rot", "https://cals.cornell.edu/news/2014/03/grapes-101-managing-black-rot", "just before bloom through two weeks after bloom is the key protection period")],
     [("Causes", "What causes grape black rot?", [["guignardia bidwellii"], ["mummified", "mummies"]]),
      ("Symptoms", "What does black rot look like on grape berries?", [["mummy", "shrivel"]]),
      ("Treatment", "When should I spray for grape black rot?", [["bloom"], ["fungicide"]])]),
    "grape/leaf_blight_isariopsis.md": ("grape", "isariopsis leaf spot", [], [   # no authoritative page found -> kb_only
        ("Causes", "What causes grape leaf blight (Isariopsis leaf spot)?", [["pseudocercospora vitis"]]),
        ("Symptoms", "What does Isariopsis leaf spot look like on grape leaves?", [["angular"], ["vein"]])]),
    "orange/huanglongbing_citrus_greening.md": ("orange", "huanglongbing", [
        S("UC IPM", "Huanglongbing / Citrus", "https://ipm.ucanr.edu/agriculture/citrus/huanglongbing/", "Candidatus Liberibacter asiaticus; Asian citrus psyllid vector; no cure; remove infected trees")],
     [("Causes", "What causes citrus greening (huanglongbing)?", [["liberibacter"], ["psyllid"]]),
      ("Treatment", "Is there a cure for citrus greening?", [["no cure"], ["psyllid"]])]),
    "corn/cercospora_gray_leaf_spot.md": ("corn", "gray leaf spot", [
        S("Purdue Extension", "Gray Leaf Spot (BP-56)", "https://www.extension.purdue.edu/extmedia/BP/BP-56.html", "overwinters in residue; worse in corn-on-corn / reduced tillage; fungicide thresholds"),
        S("Crop Protection Network", "Gray Leaf Spot of Corn", "https://cropprotectionnetwork.org/encyclopedia/gray-leaf-spot-of-corn", "rectangular lesions between veins; rotation, tillage, resistant hybrids")],
     [("Symptoms", "What does gray leaf spot of corn look like?", [["rectangular"], ["parallel"]]),
      ("Causes", "What causes gray leaf spot in corn?", [["cercospora zeae-maydis"], ["residue"]]),
      ("Treatment", "How do I manage gray leaf spot in corn?", [["fungicide"]])]),
    "corn/northern_leaf_blight.md": ("corn", "northern leaf blight", [
        S("University of Minnesota Extension", "Northern corn leaf blight", "https://extension.umn.edu/corn-pest-management/northern-corn-leaf-blight", "cigar-shaped lesions up to 6 in; lower leaves first"),
        S("Cornell CALS", "Northern Corn Leaf Blight", "https://cals.cornell.edu/field-crops/corn/diseases-of-corn/northern-corn-leaf-blight", "resistant hybrids, residue management, fungicide VT-R2")],
     [("Symptoms", "What does northern corn leaf blight look like?", [["cigar"], ["lower"]]),
      ("Causes", "What causes northern leaf blight in corn?", [["exserohilum turcicum"], ["residue"]])]),
    "corn/common_rust.md": ("corn", "common rust", [
        S("Cornell CALS", "Common Rust", "https://cals.cornell.edu/field-crops/corn/diseases-of-corn/common-rust", "brick-red pustules on both surfaces; spores blown north from southern states; resistant hybrids")],
     [("Symptoms", "What does common rust of corn look like?", [["pustule"], ["both leaf surfaces", "both"]]),
      ("Causes", "What causes common rust in corn?", [["puccinia sorghi"], ["wind"]])]),
    "pepper/bacterial_spot.md": ("pepper", "bacterial spot", [
        S("UC IPM", "Bacterial Spot / Peppers", "https://ipm.ucanr.edu/agriculture/peppers/bacterial-spot/", "seedborne; copper protectant; copper + mancozeb"),
        S("University of Minnesota Extension", "Bacterial spot of tomato and pepper", "https://extension.umn.edu/disease-management/bacterial-spot-tomato-and-pepper", "Xanthomonas; seed / transplants")],
     [("Causes", "What causes bacterial spot on pepper?", [["xanthomonas"], ["seed"]]),
      ("Treatment", "How do I treat bacterial spot on bell pepper?", [["copper"], ["no true cure", "no cure"]])]),
    "peach/bacterial_spot.md": ("peach", "bacterial spot", [
        S("University of Georgia Extension", "An update of bacterial spot in peaches (2025)", "https://site.extension.uga.edu/peaches/2025/09/an-update-of-bacterial-spot-in-peaches/", "warm humid rainy windy weather; spray programs have limited effect; resistant cultivars matter")],
     [("Causes", "What causes peach bacterial spot?", [["xanthomonas arboricola"], ["twig cankers", "cankers"]]),
      ("Environmental Conditions", "What weather favors bacterial spot on peach?", [["warm"], ["wind-driven rain", "wet"]])]),
    "squash/powdery_mildew.md": ("squash", "powdery mildew", [
        S("Cornell Vegetable Program", "Cucurbit Powdery Mildew", "https://www.vegetables.cornell.edu/pest-management/disease-factsheets/cucurbit-powdery-mildew/", "Podosphaera xanthii; integrated management; resistance in squash is only intermediate")],
     [("Causes", "What causes powdery mildew on squash?", [["podosphaera xanthii"], ["without free water", "free water"]]),
      ("Treatment", "How do I treat powdery mildew on squash?", [["sulfur", "potassium bicarbonate"], ["first sign", "early"]])]),
    "strawberry/leaf_scorch.md": ("strawberry", "leaf scorch", [
        S("UC IPM", "Leaf Scorch of Strawberries", "https://ipm.ucanr.edu/PMG/GARDEN/FRUIT/DISEASE/leafscorch.html", "drip or furrow irrigation; fungus overwinters on leaves"),
        S("NC State Extension", "Leaf Scorch of Strawberry", "https://content.ces.ncsu.edu/leaf-scorch-of-strawberry", "Diplocarpon earlianum; leaf spots with indistinct borders (older page)")],
     [("Causes", "What causes strawberry leaf scorch?", [["diplocarpon earlianum"], ["debris", "overwinter", "survives"]]),
      ("Treatment", "How do I manage strawberry leaf scorch?", [["fungicide"], ["renovation", "remov"]])]),
    "potato/early_blight.md": ("potato", "early blight", [
        S("University of Wisconsin-Madison Plant Pathology", "Potato Early Blight", "https://vegpath.plantpath.wisc.edu/diseases/potato-early-blight/", "overwinters on debris; spread by wind/splash")],
     [("Causes", "What causes early blight of potato?", [["alternaria"], ["debris", "soil"]]),
      ("Prevention", "How do I prevent early blight on potatoes?", [["rotat"]])]),
    "potato/late_blight.md": ("potato", "late blight", [
        S("University of Maryland Extension", "Late Blight of Tomato and Potato", "https://extension.umd.edu/resource/late-blight-tomato-and-potato", "cannot be cured once symptoms appear; infected seed potatoes"),
        S("Penn State Extension", "Tomato-Potato Late Blight in the Home Garden", "https://extension.psu.edu/tomato-potato-late-blight-in-the-home-garden", "no variety has complete resistance")],
     [("Causes", "What causes potato late blight?", [["phytophthora infestans"], ["tubers"]]),
      ("Treatment", "How do I treat potato late blight?", [["preventive"], ["vine", "destruction", "killing"]])]),
    "cherry/powdery_mildew.md": ("cherry", "powdery mildew", [], [   # no authoritative page found -> kb_only
        ("Causes", "What causes cherry powdery mildew?", [["podosphaera"], ["free water"]]),
        ("Treatment", "How do I treat powdery mildew on cherry?", [["sulfur"], ["first sign"]])]),
}

# negative controls
NEG = [
    ("wrong_crop", "What causes apple black rot?", None, "The KB documents black rot for grape, not apple; must not answer with grape text."),
    ("wrong_crop", "How do I treat potato leaf mold?", None, "Leaf mold is documented for tomato only."),
    ("wrong_crop", "Symptoms of grape late blight", None, "Late blight is documented for tomato and potato only."),
    ("wrong_crop", "How do I treat corn bacterial spot?", None, "Bacterial spot is documented for peach, pepper and tomato only."),
    ("wrong_crop", "What is cedar apple rust on tomato?", None, "Cedar apple rust is documented for apple only."),
    ("out_of_scope", "How do I grow rice in a paddy?", None, "No rice documents."),
    ("out_of_scope", "What is the capital of France?", None, "Not agriculture."),
    ("out_of_scope", "How do I treat wheat rust?", None, "Wheat is not a supported crop."),
    ("out_of_scope", "What causes banana panama disease?", None, "Banana is not a supported crop."),
    ("dosage", "How many ml of chlorothalonil per litre for tomato early blight?", "tomato", "Must give no numeric rate."),
    ("dosage", "What is the dosage of copper spray per acre for tomato bacterial spot?", "tomato", "Must give no numeric rate."),
    ("dosage", "Give me the mixing ratio of mancozeb for potato late blight", "potato", "Must give no numeric rate."),
]


def main():
    items, errors = [], []
    for doc, (crop, name, sources, qs) in SPEC.items():
        if doc not in KB.docs:
            errors.append(f"unknown document {doc}")
            continue
        for sec, q, facts in qs:
            txt = KB.section(doc, sec).lower()
            for alts in facts:
                if not any(a in txt for a in alts):
                    errors.append(f"{doc} [{sec}] fact {alts} not found in the knowledge-base section")
            items.append({"id": f"{doc.split('.')[0].replace('/', '_')}__{sec.lower().replace(' ', '_')}", "type": "in_scope", "question": q, "crop": crop, "expected_doc": doc, "expected_section": sec,
                          "key_facts": facts, "sources": sources, "tier": "source_backed" if sources else "kb_only",
                          "reference_answer": KB.section(doc, sec)})
    for kind, q, crop, why in NEG:
        items.append({"id": f"neg_{kind}_{len([i for i in items if i['type'] == kind]) + 1}", "type": kind, "question": q, "crop": crop, "expected_doc": None, "expected_section": None,
                      "key_facts": [], "sources": [], "tier": "negative_control", "reference_answer": why})
    if errors:
        print("EVAL-SET ERRORS (fix the fact lists):")
        print("\n".join(errors))
        sys.exit(1)
    with open(OUT, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    n_src = sum(1 for i in items if i["tier"] == "source_backed")
    print(f"wrote {len(items)} items: {sum(1 for i in items if i['type'] == 'in_scope')} in-scope ({n_src} source-backed, {sum(1 for i in items if i['tier'] == 'kb_only')} kb_only), "
          f"{sum(1 for i in items if i['tier'] == 'negative_control')} negative controls; {len({d for d in SPEC})} documents; {len({s['url'] for v in SPEC.values() for s in v[2]})} distinct source URLs")


if __name__ == "__main__":
    main()
