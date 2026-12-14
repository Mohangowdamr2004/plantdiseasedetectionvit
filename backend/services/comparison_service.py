"""
comparison_service.py
---------------------
Healthy-versus-diseased comparison shown next to a prediction.

* Healthy reference photographs: backend/reference_images/ (built by ml/evaluation/build_healthy_references.py). Each one is a
  PlantVillage-style test-split image whose dataset label is "<Crop>___healthy" and that four independent classifiers
  predicted as that healthy class. They are clearly *reference examples*, never the user's photo, not certified disease-free
  plants and not field photographs. A crop whose dataset has no healthy class (Orange, Squash) gets NO reference image and
  the response says why -- nothing is substituted.
* "Visible differences": verbatim text from the project knowledge base (disease Symptoms / Distinguishing Features and the
  crop's healthy-leaf description). It describes typical appearance; it is NOT an automated measurement of the uploaded photo.
"""

import hashlib
import json
import logging
from pathlib import Path

from ml.common.labels import crop_key, crop_of, parse_label

logger = logging.getLogger(__name__)
KB_PREFIX = "legacy_flask_app/knowledge_base/"
COMPARISON_NOTE = (
    "The reference is an example photograph from the PlantVillage-style dataset (dataset label: healthy; four independent "
    "classifiers agree). It is not your photo, not a certified disease-free plant, and not a field photograph. The descriptions "
    "are typical-appearance text from the Plantify knowledge base (project-authored, no external literature citations); they are "
    "not an automated measurement of your image. Compare by eye and confirm with a local agricultural extension service.")


class ReferenceService:
    def __init__(self, ref_dir):
        self.ref_dir = Path(ref_dir)
        self.doc, self.refs = {}, {}
        manifest = self.ref_dir / "references.json"
        if not manifest.is_file():
            logger.warning("no healthy reference manifest at %s; the comparison will report 'no reference available'", manifest)
            return
        try:
            self.doc = json.load(open(manifest, encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("could not read %s: %s", manifest, exc)
            return
        for key, ref in self.doc.get("references", {}).items():
            path = self.ref_dir / ref["file"]
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"]:
                self.refs[key] = ref
            else:  # a missing or modified file is never served as a "verified" reference
                logger.error("healthy reference %s is missing or its SHA-256 does not match; it will not be used", key)

    def image_path(self, key):
        ref = self.refs.get(key)
        return (self.ref_dir / ref["file"]) if ref else None

    def for_label(self, raw_label):
        plant = parse_label(raw_label)["plant"]
        key = crop_key(crop_of(raw_label))
        ref = self.refs.get(key)
        if not ref:
            return {"available": False, "crop": plant, "crop_key": key,
                    "reason": (f"No healthy reference image is available for {plant}: the dataset has no healthy class for this crop."
                               if crop_of(raw_label) in self.doc.get("crops_without_healthy_class", [])
                               else f"No verified healthy reference image is available for {plant}.")}
        return {"available": True, "crop": plant, "crop_key": key, "image_url": f"/api/reference/healthy/{key}",
                "caption": f"Healthy {plant} reference example (not your photo)",
                "provenance": {"source_dataset_path": ref["source_dataset_path"], "dataset_label": ref["dataset_label"],
                               "dataset_split": ref["dataset_split"], "sha256": ref["sha256"],
                               "agreeing_models": sorted(ref["model_predictions"]),
                               "selection_rule": ref["selection_rule"]}}


class ComparisonService:
    def __init__(self, kb, references: ReferenceService):
        self.kb, self.references = kb, references

    def _block(self, doc_key, section):
        text = self.kb.section(doc_key, section) if doc_key else ""
        if not text or text.strip().upper() == "N/A":
            return {"available": False, "text": None, "source": None}
        return {"available": True, "text": text, "source": {"document": KB_PREFIX + doc_key, "section": section}}

    def build(self, prediction):
        raw = prediction["raw_label"]
        healthy = bool(prediction["is_healthy"])
        doc = self.kb.doc_for_label(raw)
        healthy_doc = self.kb.doc_for_label(f"{crop_of(raw)}___healthy")
        out = {
            "status": "healthy" if healthy else "diseased",
            "plant": prediction["plant"],
            "disease": None if healthy else prediction["disease"],
            "prediction_confidence": prediction["confidence"],
            "reference": self.references.for_label(raw),
            "healthy_appearance": self._block(healthy_doc, "Symptoms"),
            "note": COMPARISON_NOTE,
        }
        if healthy:
            out["warning_signs"] = self._block(healthy_doc, "Warning Signs")
        else:
            out["disease_symptoms"] = self._block(doc, "Symptoms")
            out["distinguishing_features"] = self._block(doc, "Distinguishing Features")
        return out
