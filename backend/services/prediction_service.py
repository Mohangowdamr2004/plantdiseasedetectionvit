"""
prediction_service.py
---------------------
Runs a loaded classifier on a validated PIL image. Preprocessing is IDENTICAL to the evaluation
pipeline (ml/evaluation/evaluate_model.py): bilinear resize to the model's input size, ToTensor,
Normalize(mean, std).  The optional explanation (attention rollout for ViT, Grad-CAM for MobileNetV2/CNN, see
explainability_service.py), the healthy-vs-diseased comparison and the structured guidance are computed afterwards from the
same weights/labels and never feed back into the prediction.
"""

import logging
import time

import torch
from torchvision import transforms as T

from backend.services.explainability_service import explain as explain_image
from backend.services.model_registry import run_with_gpu_recovery
from ml.common.labels import parse_label
from ml.ood.decision import ACCEPTED_STATES, UNCERTAIN_PREDICTION
from ml.ood.embedding import FeatureTap

logger = logging.getLogger(__name__)
# Wording required by the project reviewers. The score is the softmax output for the predicted class: it is NOT disease severity,
# NOT an infection percentage, and (because of label smoothing / over-confident networks) NOT a calibrated probability.
CONFIDENCE_NOTE = ("Prediction confidence represents the model's score for its predicted class. It does not indicate the "
                   "percentage of the leaf or plant affected by disease.")


VALIDATED_DISCLAIMER = ("The image passed Plantify's validation checks, which reduce but do not eliminate the chance of a wrong or unrelated-image diagnosis. "
                        "Treat the result as decision support and confirm with a local agricultural extension service.")
UNVALIDATED_DISCLAIMER = ("The classifier only knows the 36 PlantVillage leaf classes and cannot tell whether a photo is a leaf at all; "
                          "this image was not validated, so treat the result with caution.")
REJECTED_DISCLAIMER = "No diagnosis is given for this image. This is not a statement that the plant is healthy or diseased."


class PredictionService:
    def __init__(self, registry, recommender, config, comparison=None, validator=None, guidance=None):
        self.registry, self.recommender, self.cfg = registry, recommender, config
        self.comparison = comparison  # optional ComparisonService (healthy reference + knowledge-base differences)
        self.validator = validator    # optional ValidationService (quality / plant presence / OOD / uncertainty)
        self.guidance = guidance      # optional GuidanceService (retrieval-based guidance for rejected / uncertain images)
        self._tf_cache = {}

    def _transform(self, lm):
        key = (lm.key, lm.image_size)
        if key not in self._tf_cache:
            self._tf_cache[key] = T.Compose([
                T.Resize((lm.image_size, lm.image_size), interpolation=T.InterpolationMode.BILINEAR),
                T.ToTensor(), T.Normalize(lm.mean, lm.std)])
        return self._tf_cache[key]

    def predict(self, image, model_key, top_k=None, explain=False):
        """Serialised GPU inference with one automatic recovery from CUDA out-of-memory (see model_registry.run_with_gpu_recovery)."""
        return run_with_gpu_recovery(self.registry, self._predict, image, model_key, top_k, explain)

    def _predict(self, image, model_key, top_k=None, explain=False):
        lm = self.registry.get(model_key)  # may raise KeyError / FileNotFoundError / ValueError
        top_k = top_k or self.cfg["TOP_K"]
        x = self._transform(lm)(image).unsqueeze(0).to(lm.device)
        t0 = time.perf_counter()
        with torch.no_grad(), FeatureTap(lm.model) as tap:   # one forward pass: logits + the embedding the OOD detector needs
            logits = lm.logits(x).float()
            if lm.device.type == "cuda":
                torch.cuda.synchronize()
        if self.validator is not None and self.validator.view_for(model_key) == "tta_flip":
            with torch.no_grad():      # this model's temperature and threshold were fitted on flip-averaged logits: serve it the same way (features / Grad-CAM stay on the unflipped view)
                logits = (logits + lm.logits(torch.flip(x, dims=[3])).float()) / 2
        inference_ms = (time.perf_counter() - t0) * 1000
        probs = torch.softmax(logits, 1)[0]
        conf, idx = torch.topk(probs, k=min(top_k, probs.numel()))
        top = []
        for c, i in zip(conf.tolist(), idx.tolist()):
            info = parse_label(lm.classes[i])
            top.append({"class_index": i, "raw_label": info["raw"], "plant": info["plant"],
                        "disease": info["disease"], "is_healthy": info["is_healthy"], "confidence": round(c, 6)})
        best = top[0]
        spec = self.registry.specs[model_key]
        base = {"model": {"key": model_key, "label": spec["label"], "role": spec["role"], "kind": spec["kind"]},
                "inference_ms": round(inference_ms, 2), "device": str(lm.device)}

        # ---- image validation: decides whether the prediction may be presented as a diagnosis at all ----
        validation = None
        if self.validator is not None:
            validation = self.validator.validate(image, model_key, self.registry.checkpoint_path(model_key), logits[0].cpu().numpy(),
                                                 tap.feat[0].cpu().numpy(), best["is_healthy"])
        performed = bool(validation and validation["performed"])
        state = validation["state"] if performed else None
        if performed and state not in ACCEPTED_STATES:
            return self._not_confirmed(base, validation, state, logits, lm)

        threshold = self.cfg["LOW_CONFIDENCE_THRESHOLD"]
        result = {
            **base,
            "validation": self._validation_block(validation),
            "prediction": best,
            "top_k": top,
            "low_confidence": best["confidence"] < threshold,
            "confidence_threshold": threshold,
            "confidence_label": f"Prediction confidence: {best['confidence'] * 100:.1f}%",
            "confidence_note": CONFIDENCE_NOTE,
            "confidence_calibrated": False,
            "recommendation": self.recommender.get(best["raw_label"]),
            "structured_guidance": self.recommender.structured(best["raw_label"]),
            "comparison": self.comparison.build(best) if self.comparison else None,
            "explanation": None,
            "disclaimer": (VALIDATED_DISCLAIMER if performed else UNVALIDATED_DISCLAIMER),
        }
        if explain:
            result["explanation"] = explain_image(lm, image, x, best["class_index"])
        return result

    @staticmethod
    def _validation_block(validation):
        """The validation object returned with an ACCEPTED (or not-validated) prediction."""
        if not validation or not validation["performed"]:
            return {"performed": False, "state": None, "accepted": None,
                    "reason": (validation or {}).get("reason", "image validation is not configured"),
                    "message": "This image was NOT validated, so the prediction below is unverified: it may come from a photograph that is not a supported leaf.",
                    "limitations": (validation or {}).get("limitations", [])}
        out = dict(validation)
        out["message"] = ("The image passed the validation checks (readable, adequate quality, a plant detected, close to the supported leaf photographs, "
                          "and a calibrated score above the threshold). This does not make the diagnosis certain, and it says nothing about severity.")
        return out

    def _not_confirmed(self, base, validation, state, logits, lm):
        """A rejected / uncertain image: NO disease prediction, recommendation, comparison or heat-map is returned for it."""
        candidates = []
        if state == UNCERTAIN_PREDICTION:   # unconfirmed candidates with TEMPERATURE-SCALED scores, shown only with an explicit 'not confirmed' label
            T = validation["checks"]["uncertainty"]["temperature"]
            p = torch.softmax(logits / T, 1)[0]
            c, i = torch.topk(p, k=min(3, p.numel()))
            for score, k in zip(c.tolist(), i.tolist()):
                info = parse_label(lm.classes[k])
                candidates.append({"raw_label": info["raw"], "plant": info["plant"], "disease": info["disease"], "is_healthy": info["is_healthy"],
                                   "calibrated_score": round(score, 4), "confirmed": False})
        guidance = self.guidance.for_state(state, validation, candidates) if self.guidance else None
        validation = dict(validation)
        validation["message"] = guidance["why"] if guidance else state
        return {**base, "validation": validation, "prediction": None, "top_k": [], "candidates": candidates, "low_confidence": None,
                "recommendation": None, "structured_guidance": None, "comparison": None, "explanation": None,
                "guidance": guidance, "disclaimer": REJECTED_DISCLAIMER}
