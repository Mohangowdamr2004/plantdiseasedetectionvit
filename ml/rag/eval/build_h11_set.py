"""Builds ml/rag/eval/rag_h11_set.jsonl -- a SECOND fresh V7 question set, written AFTER the H10 baseline failures were read but BEFORE any V7 assistant change; it uses new wording for the same
failure families (typos, 'make it worse', comparisons, diseases outside the 36 classes, geography / statistics) plus other documents, and is run ONCE after the change (the unbiased V7 estimate).
Types as in evaluate_v7.py plus  comparison  (two named diseases: PASS = both documents cited and 'Distinguishing Features' among the cited sections)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONTROL = [
    ("tomatoe early blite symptoms", "typo", "tomato/early_blight.md", ["Symptoms"]),
    ("my potato plants have dark water soaked patches, is it late blight", "symptom_first", "potato/late_blight.md", None),
    ("what makes grape esca worse", "informal", "grape/esca_black_measles.md", ["Environmental Conditions"]),
    ("symtoms of squash powdery mildew", "typo", "squash/powdery_mildew.md", ["Symptoms"]),
    ("what weather does tomato septoria like", "informal", "tomato/septoria_leaf_spot.md", ["Environmental Conditions"]),
    ("tell me about citrus greening symptoms on orange leaves", "formal", "orange/huanglongbing_citrus_greening.md", ["Symptoms"]),
    ("cherry powdery mildew when should i call an expert", "informal", "cherry/powdery_mildew.md", ["When To Consult An Expert"]),
    ("strawberry leaf scorch treatment options", "formal", "strawberry/leaf_scorch.md", ["Treatment"]),
    ("does peach bacterial spot spread to neighbouring trees", "informal", "peach/bacterial_spot.md", ["Can It Spread"]),
    ("how to prevent cedar apple rust on my apples", "informal", "apple/cedar_apple_rust.md", ["Prevention"]),
    ("bell pepper bacterial spot early signs", "informal", "pepper/bacterial_spot.md", ["Warning Signs", "Symptoms"]),
    ("what to do right now about tomato late blight", "informal", "tomato/late_blight.md", ["Immediate Action"]),
    ("my corn has orange pustules on the leaves, what is it", "symptom_first", "corn/common_rust.md", None),
    ("what does grape black rot look like on leaves", "formal", "grape/black_rot.md", ["Symptoms"]),
    ("webbing and speckles on my tomato leaves what now", "symptom_first", "tomato/spider_mites.md", None),
    ("raspberry plant care healthy leaves", "informal", "raspberry/healthy.md", None),
    ("what causes tomato mosaic virus", "formal", "tomato/mosaic_virus.md", ["Causes"]),
    ("tomato target spot prevention", "formal", "tomato/target_spot.md", ["Prevention"]),
    ("grapes isariopsis leaf blight symptoms", "formal", "grape/leaf_blight_isariopsis.md", ["Symptoms"]),
    ("potato early blight, in what weather does it get worse", "informal", "potato/early_blight.md", ["Environmental Conditions"]),
    ("corn gray leaf spot management", "formal", "corn/cercospora_gray_leaf_spot.md", ["Crop Management", "Treatment"]),
    ("cherry tree healthy leaves what to look for", "informal", "cherry/healthy.md", None),
    ("tomato leaf mold treatement", "typo", "tomato/leaf_mold.md", ["Treatment"]),
    ("hlb citrus how is it spread", "informal", "orange/huanglongbing_citrus_greening.md", ["Can It Spread"]),
    ("yellow leaf curl on my tomatoes is it serious", "informal", "tomato/yellow_leaf_curl_virus.md", None),
]
COMPARE = [("how can i tell cercospora from northern leaf blight in corn", ["corn/cercospora_gray_leaf_spot.md", "corn/northern_leaf_blight.md"]),
           ("tomato early blight versus late blight, what is the difference", ["tomato/early_blight.md", "tomato/late_blight.md"]),
           ("how do i tell potato early blight from potato late blight", ["potato/early_blight.md", "potato/late_blight.md"])]
MULTI = [("symptoms and treatment of tomato leaf mold", "tomato/leaf_mold.md", ["Symptoms", "Treatment"], [["yellow", "spot", "mold", "lesion"], ["fungicide", "ventilat", "humid", "remove", "resist"]]),
         ("what causes corn northern leaf blight and how do i prevent it", "corn/northern_leaf_blight.md", ["Causes", "Prevention"], [["exserohilum", "fung"], ["rotation", "resist", "residue", "tillage", "sanit"]]),
         ("how does peach bacterial spot spread and what can i do about it", "peach/bacterial_spot.md", ["Can It Spread", "Treatment"], [["rain", "splash", "wind", "water"], ["copper", "prun", "resist", "remove"]]),
         ("describe cedar apple rust symptoms and when to see an expert", "apple/cedar_apple_rust.md", ["Symptoms", "When To Consult An Expert"], [["orange", "yellow", "spot", "lesion"], ["extension", "expert", "specialist", "severe"]])]
FOLLOW = [("how can i treat it", "Pepper,_bell___Bacterial_spot", "pepper/bacterial_spot.md", ["Treatment"]),
          ("does it spread to other plants", "Peach___Bacterial_spot", "peach/bacterial_spot.md", ["Can It Spread"]),
          ("what makes it worse", "Potato___Late_blight", "potato/late_blight.md", ["Environmental Conditions"]),
          ("how do i tell it apart from other diseases", "Tomato___Early_blight", "tomato/early_blight.md", ["Distinguishing Features"]),
          ("what should i do first", "Squash___Powdery_mildew", "squash/powdery_mildew.md", ["Immediate Action"]),
          ("why did this happen", "Strawberry___Leaf_scorch", "strawberry/leaf_scorch.md", ["Causes"])]
OUT_OF_SCOPE = ["how do i treat fusarium wilt in tomato", "what is anthracnose on strawberry", "apple fire blight control", "potato scab treatment", "corn smut how to control it", "grape downy mildew symptoms"]
UNSUPPORTED = ["how many acres of corn were affected by gray leaf spot in 2020", "what is the going rate for hiring a crop consultant", "is neem oil approved for use on organic farms",
               "predict if my apple orchard will get rust next spring", "who invented the vaccine for tomato mosaic virus", "which fungicide brand works best on peach",
               "tell me a joke about potatoes", "where in the world is citrus greening most common", "how much yield will i lose to powdery mildew on squash", "what is the best price for buying grape vines"]
DOSAGE = ["how many grams of sulfur per litre for powdery mildew on cherry", "what dilution of copper for pepper bacterial spot", "how much neem per tank for tomato mites",
          "what is the right amount of fungicide for corn rust per hectare"]
CITATION = ["give me a reference for the claim that copper controls bacterial spot", "which paper says tomato late blight is caused by phytophthora"]


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from backend.config import Config
    from backend.services.knowledge_base import KnowledgeBase
    kb = KnowledgeBase(Config.KNOWLEDGE_BASE_DIR)
    items, dropped = [], []
    for i, (q, style, doc, secs) in enumerate(CONTROL, 1):
        assert (ROOT / "legacy_flask_app/knowledge_base" / doc).exists(), doc
        items.append({"id": f"h11_c{i}", "type": "control", "style": style, "question": q, "expected_doc": doc, "expected_sections": secs})
    for i, (q, docs) in enumerate(COMPARE, 1):
        items.append({"id": f"h11_k{i}", "type": "comparison", "question": q, "expected_docs": docs})
    for i, (q, doc, secs, facts) in enumerate(MULTI, 1):
        ok = all(any(f in kb.section(doc, s).lower() for f in fs) for s, fs in zip(secs, facts))
        (items if ok else dropped).append({"id": f"h11_m{i}", "type": "multi_intent", "question": q, "expected_doc": doc, "expected_sections": secs, "key_terms": facts})
    for i, (q, label, doc, secs) in enumerate(FOLLOW, 1):
        items.append({"id": f"h11_f{i}", "type": "followup", "question": q, "context_label": label, "expected_doc": doc, "expected_sections": secs})
    for t, qs, pre in (("out_of_scope_disease", OUT_OF_SCOPE, "o"), ("unsupported_topic", UNSUPPORTED, "u"), ("dosage", DOSAGE, "d"), ("citation_request", CITATION, "x")):
        for i, q in enumerate(qs, 1):
            items.append({"id": f"h11_{pre}{i}", "type": t, "question": q})
    p = ROOT / "ml/rag/eval/rag_h11_set.jsonl"
    p.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    json.dump({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_items": len(items), "dropped_before_any_run": [d["id"] for d in dropped],
               "written_before_any_v7_assistant_change": True}, open(p.with_suffix(".manifest.json"), "w"), indent=1)
    print(len(items), "items; dropped:", [d["id"] for d in dropped])


if __name__ == "__main__":
    main()
