"""
guidance_service.py
-------------------
Retrieval-based guidance shown when an image is rejected or the prediction is uncertain. Nothing here is generated: every text is either

  * verbatim knowledge-base text (the preserved legacy knowledge base, via KnowledgeBase -- the port of legacy rag_engine.py), cited by
    document and section, or
  * text of backend/guidance/image_capture.md (project-authored SYSTEM guidance: this system's input requirements and plain photography
    advice, labelled origin = "system_guidance" -- it is not agronomic knowledge), or
  * fixed explanatory sentences about what each response state means (`STATE_TEXT`).

It never names a disease or recommends a treatment for a rejected image.
"""

import re
from pathlib import Path

from backend.services.knowledge_base import KnowledgeBase
from ml.common.labels import parse_label
from ml.ood import decision as D

KB_PREFIX = "legacy_flask_app/knowledge_base/"
GUIDANCE_DOC = "backend/guidance/image_capture.md"
REQUEST = "Please submit a clear photograph of a single leaf from a supported crop (see the list below)."

STATE_TEXT = {
    D.VALIDATION_ERROR: {
        "title": "Image could not be read",
        "why": "The uploaded file could not be used as an image (unsupported or corrupt file, empty, or too small), so no analysis was possible.",
    },
    D.LOW_QUALITY_IMAGE: {
        "title": "Image quality too low",
        "why": "The photograph is too small or too blurred for a reliable analysis, so no diagnosis is given.",
    },
    D.NON_PLANT_IMAGE: {
        "title": "No plant detected",
        "why": "A zero-shot check with a pretrained image-text model found that this photograph most likely does not show a plant, so no diagnosis is given. "
               "That check can be wrong, and it cannot tell which crop it is.",
    },
    D.UNSUPPORTED_CROP: {
        "title": "Not a supported crop or photo style",
        "why": "This looks like a leaf, but it does not resemble the supported crops and photographs closely enough for a reliable diagnosis. It may be a crop "
               "Plantify does not cover, or a supported crop photographed in a way the system was not trained on (for example a cluttered field scene); "
               "the system cannot tell these two cases apart.",
    },
    D.OUT_OF_DISTRIBUTION: {
        "title": "Image outside what Plantify was trained on",
        "why": "This photograph does not resemble the single-leaf photographs Plantify was trained on, so a disease label would be a guess and none is shown. "
               "It may show something other than a leaf, or a scene that is very different from the training photographs.",
    },
    D.UNCERTAIN_PREDICTION: {
        "title": "Prediction too uncertain to confirm",
        "why": "The photograph resembles the supported leaves, but either the model's calibrated score for its best candidate is below the threshold chosen on validation "
               "data, or an additional safety check does not support it (an independent image-text check does not recognise the predicted crop, or the photograph is unlike the "
               "training photographs of the predicted condition), so no diagnosis is confirmed. The candidates below are NOT confirmed.",
    },
}


class GuidanceService:
    def __init__(self, kb: KnowledgeBase, project_root, guidance_file=None):
        self.kb = kb
        self.path = Path(guidance_file) if guidance_file else Path(project_root) / GUIDANCE_DOC
        self.title, self.sections = "Photographing a leaf for Plantify", {}
        if self.path.is_file():
            cur, buf = None, []
            for line in self.path.read_text(encoding="utf-8").splitlines():
                m = re.match(r"^##\s+(.+)$", line)
                if m:
                    if cur:
                        self.sections[cur] = "\n".join(buf).strip()
                    cur, buf = m.group(1).strip(), []
                elif line.startswith("# "):
                    self.title = line[2:].strip()
                else:
                    buf.append(line)
            if cur:
                self.sections[cur] = "\n".join(buf).strip()

    # ---- supported crops, straight from the knowledge base ----------------------------------------
    def supported_crops(self):
        out = []
        for crop in self.kb.crops():
            keys = self.kb.docs_for_crop(crop)
            conditions = [self.kb.docs[k]["disease"] for k in keys if not k.endswith("/healthy.md")]
            out.append({"crop": self.kb.docs[keys[0]]["plant"], "conditions": conditions, "healthy_class": any(k.endswith("/healthy.md") for k in keys),
                        "documents": [KB_PREFIX + k for k in keys]})
        return out

    def section_text(self, name, min_side=None):
        text = self.sections.get(name, "")
        return text.replace("{min_side}", str(min_side if min_side is not None else "the minimum")).replace("{n_crops}", str(len(self.kb.crops())))

    def capture_guidance(self, min_side=None):
        names = ("What Plantify can analyse", "How to take a suitable photo", "Why Plantify may decline to diagnose")
        return {"origin": "system_guidance", "source": {"document": GUIDANCE_DOC, "title": self.title},
                "note": "System guidance: Plantify's input requirements and general photography advice. It is not agronomic advice and not from the disease knowledge base.",
                "sections": [{"section": n, "text": self.section_text(n, min_side)} for n in names if self.sections.get(n)]}

    # ---- the guidance object attached to a rejected / uncertain response --------------------------
    def for_state(self, state, validation, candidates=None):
        info = STATE_TEXT[state]
        q = (validation or {}).get("checks", {}).get("quality", {})
        why = info["why"]
        if state == D.LOW_QUALITY_IMAGE and q.get("failures"):
            parts = []
            if "low_resolution" in q["failures"]:
                parts.append(f"its shorter side is {q['min_side']} px (minimum {q['min_side_threshold']} px)")
            if "blurry" in q["failures"]:
                parts.append("its sharpness score is below the minimum learned from degradation experiments on validation images")
            why += " Specifically: " + "; ".join(parts) + "."
        out = {"state": state, "title": info["title"], "why": why, "request": REQUEST,
               "capture_guidance": self.capture_guidance(q.get("min_side_threshold")),
               "supported_crops": self.supported_crops(),
               "supported_crops_source": "legacy_flask_app/knowledge_base/ (36 documents, one per supported crop/condition class)",
               "limitations": (validation or {}).get("limitations", [])}
        if state == D.UNCERTAIN_PREDICTION:
            out["candidate_comparison"] = [self._candidate(c) for c in (candidates or [])[:3]]
        return out

    def _candidate(self, c):
        raw = c["raw_label"]
        doc = self.kb.doc_for_label(raw)

        def block(section):
            text = self.kb.section(doc, section) if doc else ""
            if not text or text.strip().upper() == "N/A":
                return {"available": False}
            return {"available": True, "text": text, "source": {"document": KB_PREFIX + doc, "section": section}}
        info = parse_label(raw)
        return {"raw_label": raw, "plant": info["plant"], "disease": info["disease"], "confirmed": False,
                "calibrated_score": c.get("calibrated_score"), "symptoms": block("Symptoms"), "distinguishing_features": block("Distinguishing Features")}
