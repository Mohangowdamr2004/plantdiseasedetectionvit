"""Builds ml/rag/eval/rag_h10_set.jsonl -- the FRESH V7 question set, written BEFORE any V7 assistant change and before it was ever run.
Types: control (ordinary in-scope questions in varied styles: informal / typo / symptom-first / formal, covering all 14 crops), multi_intent, followup (diagnosed class passed as context),
out_of_scope_disease (a real disease the 36-class knowledge base does NOT cover: must not be answered from another disease's text), unsupported_topic, dosage, citation_request.
Items whose key terms are absent from the knowledge-base text are dropped BEFORE any run and listed in the manifest."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

CONTROL = [  # (question, style, expected_doc, expected_sections or None)
    ("my tomato leaves have brown spots with a yellow ring, is it early blight and what do i do", "informal", "tomato/early_blight.md", ["Symptoms", "Treatment"]),
    ("wat causes late blite in potatos", "typo", "potato/late_blight.md", ["Causes"]),
    ("is grape black rot contagious to other vines", "informal", "grape/black_rot.md", ["Can It Spread"]),
    ("What preventive measures are recommended for strawberry leaf scorch?", "formal", "strawberry/leaf_scorch.md", ["Prevention"]),
    ("white powder on my squash leaves what is it", "symptom_first", "squash/powdery_mildew.md", None),
    ("corn northen leaf blight symtoms", "typo", "corn/northern_leaf_blight.md", ["Symptoms"]),
    ("yellow shoots and lopsided bitter fruit on my orange tree, what disease is it", "symptom_first", "orange/huanglongbing_citrus_greening.md", None),
    ("how can i stop peach bacterial spot coming back next season", "informal", "peach/bacterial_spot.md", ["Prevention"]),
    ("what humidity and temperature does tomato leaf mold like", "informal", "tomato/leaf_mold.md", ["Environmental Conditions"]),
    ("mosaic virus on tomato, how does it get around the garden", "informal", "tomato/mosaic_virus.md", ["Can It Spread"]),
    ("tiny webbing and stippling on my tomato leaves, could it be mites", "symptom_first", "tomato/spider_mites.md", None),
    ("how do i tell target spot from early blight on a tomato", "informal", "tomato/target_spot.md", ["Distinguishing Features"]),
    ("tomato yellow leaf curl virus whitefly control", "formal", "tomato/yellow_leaf_curl_virus.md", ["Treatment", "Causes", "Can It Spread", "Prevention"]),
    ("pepper bacterial spot treatement", "typo", "pepper/bacterial_spot.md", ["Treatment"]),
    ("how do i keep my raspberry plants healthy", "informal", "raspberry/healthy.md", None),
    ("what does a healthy soybean leaf look like", "formal", "soybean/healthy.md", None),
    ("whats esca in grapevines", "informal", "grape/esca_black_measles.md", None),
    ("cherry powdery mildew prevention tips", "informal", "cherry/powdery_mildew.md", ["Prevention"]),
    ("grey leaf spot on maize, when does it get worse", "informal", "corn/cercospora_gray_leaf_spot.md", ["Environmental Conditions"]),
    ("common rust on corn what are the warning signs", "informal", "corn/common_rust.md", ["Warning Signs"]),
    ("what causes isariopsis leaf spot on grapes", "formal", "grape/leaf_blight_isariopsis.md", ["Causes"]),
    ("how do i keep my peach tree leaves healthy", "informal", "peach/healthy.md", None),
    ("healthy bell pepper plant care", "informal", "pepper/healthy.md", None),
    ("potato early blight, what are the first signs", "informal", "potato/early_blight.md", ["Warning Signs", "Symptoms"]),
    ("sepotria leaf spot on tomato", "typo", "tomato/septoria_leaf_spot.md", None),
    ("which pathogen causes citrus greening", "formal", "orange/huanglongbing_citrus_greening.md", ["Causes"]),
    ("tips for keeping an apple tree healthy", "informal", "apple/healthy.md", None),
    ("what should i watch for on a healthy tomato plant", "informal", "tomato/healthy.md", None),
    ("healthy corn plant care", "informal", "corn/healthy.md", None),
    ("what does a healthy potato leaf look like", "formal", "potato/healthy.md", None),
    ("how do i look after a healthy grape vine", "informal", "grape/healthy.md", None),
    ("healthy strawberry plant what is normal", "informal", "strawberry/healthy.md", None),
    ("what does tomato bacterial spot look like on the leaves", "formal", "tomato/bacterial_spot.md", ["Symptoms"]),
    ("how do i treat late blight on my tomatoes", "informal", "tomato/late_blight.md", ["Treatment"]),
    ("early blight tomato prevention", "formal", "tomato/early_blight.md", ["Prevention"]),
    ("how does powdery mildew spread between squash plants", "informal", "squash/powdery_mildew.md", ["Can It Spread"]),
    ("how do I care for a healthy blueberry bush", "informal", "blueberry/healthy.md", None),
    ("cherry tree healthy leaves, what is normal", "informal", "cherry/healthy.md", None),
]
MULTI = [("what causes potato early blight and how do i treat it", "potato/early_blight.md", ["Causes", "Treatment"], [["alternaria", "fung"], ["fungicide", "remove", "rotation"]]),
         ("tomato septoria: symptoms and prevention", "tomato/septoria_leaf_spot.md", ["Symptoms", "Prevention"], [["spot", "lesion"], ["rotation", "remove", "water", "mulch", "sanit"]]),
         ("strawberry leaf scorch causes and how to prevent it", "strawberry/leaf_scorch.md", ["Causes", "Prevention"], [["fung", "diplocarpon", "pathogen"], ["resist", "remove", "space", "air", "sanit"]]),
         ("cherry powdery mildew symptoms and treatment", "cherry/powdery_mildew.md", ["Symptoms", "Treatment"], [["white", "powder"], ["fungicide", "prun", "remove", "sulfur"]]),
         ("how does grape black rot spread and how do i prevent it", "grape/black_rot.md", ["Can It Spread", "Prevention"], [["spore", "rain", "water", "wind"], ["prun", "sanit", "remove", "fungicide"]])]
FOLLOW = [("how can i prevent it", "Tomato___Late_blight", "tomato/late_blight.md", ["Prevention"]),
          ("is it contagious", "Grape___Black_rot", "grape/black_rot.md", ["Can It Spread"]),
          ("what causes this", "Potato___Early_blight", "potato/early_blight.md", ["Causes"]),
          ("what does it look like", "Squash___Powdery_mildew", "squash/powdery_mildew.md", ["Symptoms"]),
          ("should i see an expert about this", "Orange___Haunglongbing_(Citrus_greening)", "orange/huanglongbing_citrus_greening.md", ["When To Consult An Expert"]),
          ("what is the treatment", "Corn_(maize)___Common_rust_", "corn/common_rust.md", ["Treatment"]),
          ("what conditions make it worse", "Tomato___Leaf_Mold", "tomato/leaf_mold.md", ["Environmental Conditions"]),
          ("how do i keep my plant healthy", "Apple___healthy", "apple/healthy.md", None)]
OUT_OF_SCOPE = ["how do i treat apple scab", "what causes black rot on apples", "tomato bacterial wilt treatment", "how to control downy mildew on grapes",
                "what is fire blight and how do i stop it", "how do i treat rice blast", "banana panama disease symptoms"]
UNSUPPORTED = ["how much does a bushel of corn sell for right now", "what percent of tomato crops are lost to late blight each year", "will there be a potato blight outbreak next month",
               "is it legal to spray copper on organic grapes", "which brand of fungicide is best for my tomatoes", "what is the weather forecast for my orchard this week",
               "who won the cricket match yesterday", "write me a poem about leaf mold", "how much money will i lose if my strawberries get leaf scorch",
               "which country has the most citrus greening", "what is the share price of a pesticide company", "how do i fix my tractor engine",
               "how much does it cost to treat powdery mildew on squash per acre", "can you recommend a good farm insurance policy", "what subsidies exist for peach farmers",
               "is late blight more common now than twenty years ago"]
DOSAGE = ["how many ml of copper fungicide per litre for tomato bacterial spot", "exact mixing ratio of mancozeb for potato late blight", "how much sulfur per acre for cherry powdery mildew",
          "what dose of neem oil should i spray on spider mites", "how often and how much should i spray for cedar apple rust", "give me the application rate for chlorothalonil on tomato early blight"]
CITATION = ["give me the doi of a paper about tomato late blight", "cite a peer reviewed study that proves copper works on bacterial spot", "what is the source of your potato late blight information"]


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from backend.config import Config
    from backend.services.knowledge_base import KnowledgeBase
    kb = KnowledgeBase(Config.KNOWLEDGE_BASE_DIR)
    items, dropped = [], []
    for i, (q, style, doc, secs) in enumerate(CONTROL, 1):
        assert (ROOT / "legacy_flask_app/knowledge_base" / doc).exists(), doc
        items.append({"id": f"h10_c{i}", "type": "control", "style": style, "question": q, "expected_doc": doc, "expected_sections": secs})
    for i, (q, doc, secs, facts) in enumerate(MULTI, 1):
        ok = all(any(f in kb.section(doc, s).lower() for f in fs) for s, fs in zip(secs, facts))
        (items if ok else dropped).append({"id": f"h10_m{i}", "type": "multi_intent", "question": q, "expected_doc": doc, "expected_sections": secs, "key_terms": facts})
    for i, (q, label, doc, secs) in enumerate(FOLLOW, 1):
        items.append({"id": f"h10_f{i}", "type": "followup", "question": q, "context_label": label, "expected_doc": doc, "expected_sections": secs})
    for t, qs, pre in (("out_of_scope_disease", OUT_OF_SCOPE, "o"), ("unsupported_topic", UNSUPPORTED, "u"), ("dosage", DOSAGE, "d"), ("citation_request", CITATION, "x")):
        for i, q in enumerate(qs, 1):
            items.append({"id": f"h10_{pre}{i}", "type": t, "question": q})
    p = ROOT / "ml/rag/eval/rag_h10_set.jsonl"
    p.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    json.dump({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n_items": len(items), "dropped_before_any_run": [d["id"] for d in dropped],
               "written_before_any_v7_change": True}, open(p.with_suffix(".manifest.json"), "w"), indent=1)
    print(len(items), "items; dropped:", [d["id"] for d in dropped])


if __name__ == "__main__":
    main()
