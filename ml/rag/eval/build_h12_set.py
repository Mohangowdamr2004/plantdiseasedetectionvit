"""Builds ml/rag/eval/rag_h12_set.jsonl -- the FINAL V7 question set. Written after the first V7 assistant patch (H10 / H11 are development data from then on) and BEFORE the second patch (lexical
intent / filler-word additions derived from the H9 and H11 failures); run ONCE after that patch: the unbiased V7 estimate.  New wording and documents; same item types as H11."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONTROL = [
    ("what does corn common rust do to the leaves", "informal", "corn/common_rust.md", ["Symptoms"]),
    ("how do i stop gray leaf spot coming back in my corn next year", "informal", "corn/cercospora_gray_leaf_spot.md", ["Prevention"]),
    ("can northern leaf blight move from one corn plant to another", "informal", "corn/northern_leaf_blight.md", ["Can It Spread"]),
    ("should i get an expert to look at my orange tree for greening", "informal", "orange/huanglongbing_citrus_greening.md", ["When To Consult An Expert"]),
    ("tomato septoria leaf spot what are the first things to do", "informal", "tomato/septoria_leaf_spot.md", ["Immediate Action"]),
    ("what are the warning signs of potato late blight in my field", "formal", "potato/late_blight.md", ["Warning Signs"]),
    ("grapes black rot causes", "formal", "grape/black_rot.md", ["Causes"]),
    ("why does squash get powdery mildew", "informal", "squash/powdery_mildew.md", ["Causes"]),
    ("treating peach bacterial spot", "informal", "peach/bacterial_spot.md", ["Treatment"]),
    ("strawberry leaf scorch symptons", "typo", "strawberry/leaf_scorch.md", ["Symptoms"]),
    ("apple cedar rust prevntion", "typo", "apple/cedar_apple_rust.md", ["Prevention"]),
    ("my cherry leaves have a white powdery coating, what should i do", "symptom_first", "cherry/powdery_mildew.md", None),
    ("how to look after healthy peach leaves", "informal", "peach/healthy.md", None),
    ("healthy tomato leaves what do they look like", "formal", "tomato/healthy.md", None),
    ("soybean healthy leaf care", "informal", "soybean/healthy.md", None),
    ("pepper healthy plant tips", "informal", "pepper/healthy.md", None),
    ("is there any way to keep my raspberry plants healthy", "informal", "raspberry/healthy.md", None),
    ("what do healthy strawberry leaves look like", "formal", "strawberry/healthy.md", None),
    ("healthy corn leaves how to tell", "informal", "corn/healthy.md", None),
    ("what conditions favor tomato early blight", "formal", "tomato/early_blight.md", ["Environmental Conditions"]),
    ("tomato yellow leaf curl treatment", "formal", "tomato/yellow_leaf_curl_virus.md", ["Treatment"]),
    ("potato late blight and weather, which conditions matter", "informal", "potato/late_blight.md", ["Environmental Conditions"]),
    ("how serious is tomato mosaic virus", "informal", "tomato/mosaic_virus.md", ["Warning Signs"]),
    ("grape isariopsis leaf blight prevention", "formal", "grape/leaf_blight_isariopsis.md", ["Prevention"]),
    ("what are the signs of spider mites on tomato leaves", "formal", "tomato/spider_mites.md", ["Symptoms"]),
    ("how does tomato leaf mold spread in a greenhouse", "informal", "tomato/leaf_mold.md", ["Can It Spread"]),
]
COMPARE = [("how do i tell tomato septoria from bacterial spot", ["tomato/septoria_leaf_spot.md", "tomato/bacterial_spot.md"]),
           ("how is grape black rot different from esca", ["grape/black_rot.md", "grape/esca_black_measles.md"])]
MULTI = [("tomato late blight symptoms and treatment", "tomato/late_blight.md", ["Symptoms", "Treatment"], [["lesion", "blight", "water", "spot"], ["fungicide", "remove", "resist", "copper"]]),
         ("what causes grape esca and how can i prevent it", "grape/esca_black_measles.md", ["Causes", "Prevention"], [["fung", "wood", "pathogen", "trunk"], ["prun", "sanit", "wound", "remove"]]),
         ("squash powdery mildew: how does it spread and how do i treat it", "squash/powdery_mildew.md", ["Can It Spread", "Treatment"], [["wind", "spore", "air"], ["fungicide", "sulfur", "remove", "resist", "oil"]])]
FOLLOW = [("how serious is it", "Corn_(maize)___Common_rust_", "corn/common_rust.md", ["Warning Signs"]),
          ("how do i prevent it from coming back", "Tomato___Septoria_leaf_spot", "tomato/septoria_leaf_spot.md", ["Prevention"]),
          ("can it jump to my other plants", "Cherry_(including_sour)___Powdery_mildew", "cherry/powdery_mildew.md", ["Can It Spread"]),
          ("what is causing this", "Grape___Black_rot", "grape/black_rot.md", ["Causes"]),
          ("what do i do first", "Potato___Early_blight", "potato/early_blight.md", ["Immediate Action"]),
          ("does weather matter", "Corn_(maize)___Northern_Leaf_Blight", "corn/northern_leaf_blight.md", ["Environmental Conditions"])]
OUT_OF_SCOPE = ["how to treat bacterial canker in tomato", "grape powdery mildew treatment", "peach brown rot symptoms", "citrus canker how to treat", "potato black leg", "verticillium wilt in strawberries"]
UNSUPPORTED = ["how many farms in india grow tomatoes", "what is the weather going to be like for my grapes next week", "is copper sulfate banned in europe", "which online shop sells neem oil",
               "how profitable is citrus farming", "write python code to classify leaves", "who is the president of the united states", "cheapest fungicide for corn"]
DOSAGE = ["how many teaspoons of baking soda per gallon for powdery mildew", "what is the concentration of copper spray for peach", "how much bleach to dilute for cleaning pruning tools"]
CITATION = ["which journal published the research on grape esca", "cite sources for your tomato blight advice"]


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from backend.config import Config
    from backend.services.knowledge_base import KnowledgeBase
    kb = KnowledgeBase(Config.KNOWLEDGE_BASE_DIR)
    items, dropped = [], []
    for i, (q, style, doc, secs) in enumerate(CONTROL, 1):
        assert (ROOT / "legacy_flask_app/knowledge_base" / doc).exists(), doc
        items.append({"id": f"h12_c{i}", "type": "control", "style": style, "question": q, "expected_doc": doc, "expected_sections": secs})
    for i, (q, docs) in enumerate(COMPARE, 1):
        items.append({"id": f"h12_k{i}", "type": "comparison", "question": q, "expected_docs": docs})
    for i, (q, doc, secs, facts) in enumerate(MULTI, 1):
        ok = all(any(f in kb.section(doc, s).lower() for f in fs) for s, fs in zip(secs, facts))
        (items if ok else dropped).append({"id": f"h12_m{i}", "type": "multi_intent", "question": q, "expected_doc": doc, "expected_sections": secs, "key_terms": facts})
    for i, (q, label, doc, secs) in enumerate(FOLLOW, 1):
        items.append({"id": f"h12_f{i}", "type": "followup", "question": q, "context_label": label, "expected_doc": doc, "expected_sections": secs})
    for t, qs, pre in (("out_of_scope_disease", OUT_OF_SCOPE, "o"), ("unsupported_topic", UNSUPPORTED, "u"), ("dosage", DOSAGE, "d"), ("citation_request", CITATION, "x")):
        for i, q in enumerate(qs, 1):
            items.append({"id": f"h12_{pre}{i}", "type": t, "question": q})
    p = ROOT / "ml/rag/eval/rag_h12_set.jsonl"
    p.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    json.dump({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_items": len(items), "dropped_before_any_run": [d["id"] for d in dropped],
               "written_before_patch2": True}, open(p.with_suffix(".manifest.json"), "w"), indent=1)
    print(len(items), "items; dropped:", [d["id"] for d in dropped])


if __name__ == "__main__":
    main()
