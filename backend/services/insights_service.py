"""
insights_service.py
-------------------
The individual report of ONE saved detection (GET /api/me/predictions/<id>/report).  It is assembled only from

  * the saved row of the authenticated user (what the pipeline really returned: class distribution, per-model outputs, fused confidence, tier, thresholds),
  * the project's knowledge base (verbatim sections, via RecommendationService / KnowledgeBase),
  * backend/disease_links.json (the external information page).

It runs no model and recomputes no probability. A row saved before the class distribution was stored has no `probabilities` block; for such a row the report says so and shows
the per-model top-3 scores that WERE stored, instead of inventing a distribution. The same rule as the live analysis applies to advice: treatment / prevention text is shown only
for a CONFIRMED result; an unconfirmed result gets identification-oriented text and safe general care only.
"""

from backend.services.analysis_service import SAFE_CARE
from backend.services.user_data import NotFound
from ml.common.labels import parse_label


def _name(raw):
    if not raw:
        return None
    i = parse_label(raw)
    return f"{i['plant']} — {i['disease']}"


class Insights:
    def __init__(self, data, links, recommender, guidance, kb):
        self.data, self.links, self.recommender, self.guidance, self.kb = data, links, recommender, guidance, kb

    # ------------------------------------------------------------------ probabilities
    def _probabilities(self, item, result):
        stored = result.get("probabilities")
        by_model = []
        for m in result.get("models") or []:
            tops = [{"raw_label": t.get("raw_label"), "label": _name(t.get("raw_label")), "probability": t.get("calibrated_score"), "raw_score": t.get("score")} for t in (m.get("top3") or [])
                    if t.get("raw_label") and (t.get("calibrated_score") is not None or t.get("score") is not None)]
            if tops:
                by_model.append({"key": m.get("key"), "label": m.get("label"), "items": tops, "basis": "calibrated score of this model (the input of the fusion)"})
        if stored and stored.get("items"):
            items = [{**i, "label": f"{i['crop']} — {i['disease']}"} for i in stored["items"]]
            return {"available": True, "source": "decision_distribution", "basis": stored.get("basis"), "items": items, "other_probability": stored.get("other_probability"),
                    "n_classes": stored.get("n_classes"), "meaning": stored.get("meaning"), "by_model": by_model}
        if by_model:
            return {"available": True, "source": "model_top3_only", "basis": None, "items": [], "other_probability": None, "by_model": by_model,
                    "meaning": "This result was saved before the full class distribution was stored. Only the top-3 score of each model was kept, and only those saved values are shown."}
        scores = item.get("model_scores") or []
        if item["tier"] == "SINGLE_MODEL" and scores and scores[0].get("predicted_label") and scores[0].get("confidence") is not None:
            s = scores[0]
            return {"available": True, "source": "single_model_top1", "basis": s.get("key"), "other_probability": None, "by_model": [],
                    "items": [{"raw_label": s["predicted_label"], "label": _name(s["predicted_label"]), "probability": s["confidence"]}],
                    "meaning": "A single-model prediction: only the predicted class and its score were saved."}
        return {"available": False, "source": None, "items": [], "by_model": [], "other_probability": None,
                "meaning": "No class probabilities exist for this result" + (" (the photograph was rejected before any model ran)." if item["tier"] == "UNSUITABLE" else " in the saved record.")}

    # ------------------------------------------------------------------ next steps
    def _steps(self, item, result):
        tier, raw = item["tier"], item.get("raw_label")
        steps, note = [], None
        if tier == "CONFIRMED" and raw:
            rec = self.recommender.structured(raw)
            fields = {f["key"]: f for f in (rec.get("fields") or []) + (rec.get("extra_fields") or [])}
            order = [("immediate_action", "What to do now"), ("treatment_options", "Treatment options"), ("prevention", "Prevention"), ("management", "Crop management"),
                     ("recovery_monitoring", "What to keep watching for")]
            if item.get("is_healthy"):
                order = [("management", "Keeping the plant healthy"), ("prevention", "Prevention"), ("recovery_monitoring", "What to keep watching for")]
            for key, title in order:
                f = fields.get(key)
                if f and f["status"] == "available" and f["text"].strip().upper() != "N/A":
                    steps.append({"title": title, "text": f["text"], "origin": "knowledge base", "source": (f.get("source") or {}).get("document")})
            note = rec.get("safety_note") or rec.get("disclaimer")
            kind = "confirmed"
        elif tier == "UNSUITABLE" or not raw:
            cg = self.guidance.capture_guidance()
            steps = [{"title": s["section"], "text": s["text"], "origin": "Plantify photo guidance", "source": cg["source"]["document"]} for s in cg["sections"][:2]]
            kind = "unsuitable"
        else:
            doc = self.kb.doc_for_label(raw)
            if doc:
                for sec, title in (("Symptoms", "Check these symptoms (suggested condition, not confirmed)"), ("Warning Signs", "Warning signs to watch for"),
                                   ("When To Consult An Expert", "When to ask an expert")):
                    t = self.kb.section(doc, sec)
                    if t and t.strip().upper() != "N/A":
                        steps.append({"title": title, "text": t, "origin": "knowledge base", "source": f"legacy_flask_app/knowledge_base/{doc}"})
            for i, t in enumerate(SAFE_CARE):
                steps.append({"title": ["Do not treat on this result", "Take clearer photographs", "Ask for a local opinion"][i] if i < 3 else "General care", "text": t, "origin": "Plantify safe-care guidance", "source": None})
            kind = "unconfirmed"
            note = "This result is not confirmed, so no treatment plan is shown."
        return {"kind": kind, "items": steps, "note": note}

    # ------------------------------------------------------------------ the report
    def report(self, user_id, pid):
        item = self.data.get_prediction(user_id, pid)          # raises NotFound for a row that is not this user's
        result = item.get("result") or {}
        tier = result.get("tier") or {}
        models = []
        for m in result.get("models") or []:
            models.append({"key": m.get("key"), "label": m.get("label"), "predicted_label": m.get("predicted_label"), "predicted": _name(m.get("predicted_label")),
                           "confidence": m.get("confidence"), "calibrated_confidence": m.get("calibrated_confidence"), "agrees_with_decision": m.get("agrees_with_decision")})
        if not models:
            models = [{"key": s.get("key"), "label": s.get("label"), "predicted_label": s.get("predicted_label"), "predicted": _name(s.get("predicted_label")), "confidence": s.get("confidence"),
                       "calibrated_confidence": s.get("calibrated_confidence"), "agrees_with_decision": None} for s in item.get("model_scores") or []]
        fusion = result.get("fusion") or None
        info = self.links.for_label(item["raw_label"]) if item.get("raw_label") else None
        return {"id": item["id"], "created_at": item["created_at"], "filename": item["filename"], "analysis_id": result.get("analysis_id"),
                "crop": item["crop"], "disease": item["disease"], "is_healthy": item["is_healthy"], "raw_label": item["raw_label"], "status": item["status"],
                "tier": {"key": item["tier"], "label": tier.get("label"), "headline": tier.get("headline"), "meaning": tier.get("meaning"), "kind": tier.get("kind"),
                         "confirmation_threshold": tier.get("confirmation_threshold"), "probable_threshold": tier.get("probable_threshold")},
                "confidence": item["fused_confidence"], "confidence_meaning": "the system's score for this result; not accuracy and not severity",
                "image": {"retained": item["image_retained"], "url": f"/api/me/predictions/{item['id']}/image" if item["image_retained"] else None},
                "probabilities": self._probabilities(item, result), "model_outputs": models,
                "fusion": ({k: fusion.get(k) for k in ("weights", "fused_confidence", "threshold", "models_disagree", "individual_predictions")} if fusion else None),
                "verification": result.get("verification"), "processing_ms": item["processing_ms"], "next_steps": self._steps(item, result), "disease_info": info}
