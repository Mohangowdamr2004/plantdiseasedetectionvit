"""
recommendation_service.py
-------------------------
Disease information shown after a prediction. Purely a lookup keyed by the predicted class --
it never influences the prediction.

Sources (both preserved legacy assets, read-only):
  * legacy_flask_app/knowledge_base/*.md        -> symptoms / causes / treatment / prevention / management / ...
  * legacy_flask_app/disease_description.json  -> description / cause / treatment / prevention (fallback when the
                                                  knowledge-base document lacks a section)
Missing fields are reported as unavailable (never fabricated).

get()         flat legacy-compatible dict (kept for existing clients)
structured()  the nine-part reviewer-requested structure, every field labelled with where its text came from:
                origin "knowledge_base"            verbatim text of a knowledge-base section (source document + section given)
                origin "disease_description_json"  verbatim text of the curated JSON entry
                origin "general_guidance"          fixed generic statements, NOT specific to this disease or plant
                status "unavailable"               nothing reliable is stored -- the interface must say so
Neither source is peer-reviewed literature: both are project-authored reference texts without citations, and the response
says so. No dosages, mixing rates or product recommendations are generated here; text that names chemicals is passed through
verbatim and flagged with the label-and-extension-office safety note.
"""

import json
import logging

from backend.services.chatbot_service import CHEMICAL_WORDS, SAFETY_NOTE
from backend.services.knowledge_base import KnowledgeBase
from ml.common.labels import crop_of, parse_label

logger = logging.getLogger(__name__)
KB_PREFIX = "legacy_flask_app/knowledge_base/"
JSON_SOURCE = "legacy_flask_app/disease_description.json"
DISCLAIMER = ("Informational guidance only. It does not replace advice from a local agricultural extension service; "
              "follow product labels and local regulations for any treatment.")
PROVENANCE_NOTE = ("Knowledge-base and JSON texts are project-authored reference material; they carry no external literature "
                   "citations, so 'source' here means the project document the text was copied from, not a peer-reviewed reference.")
UNAVAILABLE = {
    "treatment_options": ("Reliable treatment information for this condition is not available in the Plantify knowledge base. "
                          "Please consult a local agricultural extension service."),
    "default": "This information is not available in the Plantify knowledge base.",
}
GENERAL_GUIDANCE = [  # fixed statements; shown separately from knowledge-base text and labelled as general
    "Product choice, rate, timing and safety precautions must follow the product label and advice from your local agricultural extension service. Plantify gives no chemical dosages.",
    "This guidance describes the predicted class in general; it is not a diagnosis of your specific plant. If you are unsure, or the problem is spreading, consult a local extension service or agronomist.",
    "Prediction confidence is the model's score for its predicted class; it says nothing about how much of the plant is affected or how severe the problem is.",
]


class RecommendationService:
    def __init__(self, descriptions_file, kb: KnowledgeBase):
        self.kb = kb
        try:
            with open(descriptions_file, encoding="utf-8-sig") as fh:
                self.descriptions = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("could not load %s: %s", descriptions_file, exc)
            self.descriptions = {}

    def _json_entry(self, raw_label):
        return self.descriptions.get(raw_label) or self.descriptions.get(raw_label.replace("_", " ").title()) or {}

    def get(self, raw_label):
        d = self._json_entry(raw_label)
        doc = self.kb.doc_for_label(raw_label)
        kb_sections = {}
        if doc:
            for field, section in (("symptoms", "Symptoms"), ("immediate_action", "Immediate Action"),
                                   ("environmental_conditions", "Environmental Conditions"),
                                   ("can_it_spread", "Can It Spread"), ("when_to_consult_expert", "When To Consult An Expert")):
                kb_sections[field] = self.kb.section(doc, section) or None
        sources = []
        if d:
            sources.append(JSON_SOURCE)
        if doc:
            sources.append(f"{KB_PREFIX}{doc}")
        return {
            "description": d.get("Description"), "cause": d.get("Cause"),
            "treatment": d.get("Treatment"), "prevention": d.get("Prevention"),
            **(kb_sections or {"symptoms": None, "immediate_action": None, "environmental_conditions": None,
                               "can_it_spread": None, "when_to_consult_expert": None}),
            "available": bool(d or doc), "sources": sources, "disclaimer": DISCLAIMER,
        }

    # ---- structured (nine-part) recommendation ----------------------------------------------------------------
    def _field(self, key, title, doc, kb_section, json_entry=None, json_key=None, note=None):
        """One structured field: knowledge-base section first, curated JSON entry second, otherwise unavailable."""
        text = self.kb.section(doc, kb_section) if doc else ""
        if text and text.strip().upper() != "N/A":
            return {"key": key, "title": title, "status": "available", "origin": "knowledge_base", "text": text, "note": note,
                    "source": {"document": f"{KB_PREFIX}{doc}", "section": kb_section}}
        if json_entry and json_key and json_entry.get(json_key):
            return {"key": key, "title": title, "status": "available", "origin": "disease_description_json",
                    "text": json_entry[json_key], "note": note, "source": {"document": JSON_SOURCE, "section": json_key}}
        return {"key": key, "title": title, "status": "unavailable", "origin": None, "note": None, "source": None,
                "text": UNAVAILABLE.get(key, UNAVAILABLE["default"])}

    def structured(self, raw_label):
        info = parse_label(raw_label)
        doc = self.kb.doc_for_label(raw_label)
        entry = self._json_entry(raw_label)
        if not doc and not entry:
            return {"available": False, "is_healthy": info["is_healthy"], "treatment_status": "unavailable",
                    "fields": [], "extra_fields": [], "general_guidance": GENERAL_GUIDANCE, "sources": [],
                    "provenance_note": PROVENANCE_NOTE, "safety_note": None, "disclaimer": DISCLAIMER,
                    "message": UNAVAILABLE["treatment_options"]}
        d = self.kb.docs.get(doc, {}) if doc else {}
        name = {"key": "disease_name", "title": "Disease name", "status": "available", "origin": "knowledge_base",
                "text": d.get("disease") or info["disease"], "note": None,
                "source": {"document": f"{KB_PREFIX}{doc}", "section": "Disease"} if doc else None}
        crop = {"key": "affected_crop", "title": "Affected crop", "status": "available", "origin": "knowledge_base",
                "text": d.get("plant") or info["plant"], "note": None,
                "source": {"document": f"{KB_PREFIX}{doc}", "section": "Plant"} if doc else None}
        recovery = self._field(
            "recovery_monitoring", "Recovery monitoring", doc, "Warning Signs",
            note=("The knowledge base has no recovery timeline or follow-up schedule. This is its list of warning signs to keep "
                  "watching for while you monitor the plant."))
        fields = [
            name, crop,
            self._field("symptoms", "Symptoms", doc, "Symptoms"),
            self._field("possible_causes", "Possible causes", doc, "Causes", entry, "Cause"),
            self._field("treatment_options", "Treatment options", doc, "Treatment", entry, "Treatment"),
            self._field("prevention", "Prevention methods", doc, "Prevention", entry, "Prevention"),
            self._field("management", "Agricultural management guidance", doc, "Crop Management"),
            recovery,
        ]
        extra = [self._field("immediate_action", "What to do now", doc, "Immediate Action"),
                 self._field("environmental_conditions", "Favourable conditions", doc, "Environmental Conditions"),
                 self._field("can_it_spread", "Can it spread?", doc, "Can It Spread"),
                 self._field("when_to_consult_expert", "When to consult an expert", doc, "When To Consult An Expert")]
        used = {f["source"]["document"] for f in fields + extra if f["status"] == "available" and f["source"]}
        sources = [{"document": s, "type": "knowledge_base" if s.startswith(KB_PREFIX) else "curated_json",
                    "provenance": "project-authored reference text; no external literature citation"} for s in sorted(used)]
        treatment = next(f for f in fields if f["key"] == "treatment_options")
        text_all = " ".join(f["text"] or "" for f in fields + extra if f["status"] == "available")
        return {
            "available": True, "is_healthy": info["is_healthy"], "crop": crop_of(raw_label),
            "treatment_status": "source_available" if treatment["status"] == "available" else "unavailable",
            "fields": fields, "extra_fields": extra, "general_guidance": GENERAL_GUIDANCE, "sources": sources,
            "provenance_note": PROVENANCE_NOTE,
            "safety_note": SAFETY_NOTE if CHEMICAL_WORDS.search(text_all) else None,
            "disclaimer": DISCLAIMER,
        }
