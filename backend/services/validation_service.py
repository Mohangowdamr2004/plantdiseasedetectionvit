"""
validation_service.py
---------------------
Image validation applied to every upload BEFORE a prediction is presented as a diagnosis.

  1. readability        done earlier by backend/utils/image_utils.py (unreadable file -> HTTP 400, state VALIDATION_ERROR)
  2. quality            resolution + sharpness (ml/ood/quality.py)             -> LOW_QUALITY_IMAGE
  3. plant presence     zero-shot CLIP (ml/ood/plant_presence.py)               -> NON_PLANT_IMAGE
  4. domain / OOD       distance of the classifier's own embedding to the training distribution of the SELECTED model
                        (Mahalanobis / class-prototype / energy ... chosen per model by ml/ood/evaluate_ood.py)
                                                                              -> UNSUPPORTED_CROP / OUT_OF_DISTRIBUTION
  5. uncertainty        temperature-scaled top-1 probability                    -> UNCERTAIN_PREDICTION
The rules and thresholds come from backend/validation_artifacts/validation_config.json (written by the offline evaluation scripts, never
hand-edited) and are applied by ml.ood.decision.decide -- the same function the evaluation used to measure the error rates.

A detector is only used with the EXACT checkpoint it was fitted for (SHA-256 recorded in the config). For any other weights, validation is
reported as not performed -- it never silently applies detectors that do not belong to the model.

What this does NOT do: it cannot guarantee that an image is a supported leaf. It reduces, measurably (docs/TESTING_REPORT.md), the chance that
unrelated photographs receive a confident disease label; it does not eliminate it.
"""

import hashlib
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax

from ml.ood import decision as D
from ml.ood import scores as S
from ml.ood.plant_presence import group_scores
from ml.ood.quality import min_side, quality_failures, sharpness

logger = logging.getLogger(__name__)

LIMITATIONS = [
    "Classification confidence, out-of-distribution (OOD) checks and disease severity are three different things: confidence is the model's score for its predicted class; the OOD check asks whether the image resembles the training photographs at all; severity (how much of the plant is affected) is not measured by Plantify.",
    "The image checks reduce but do not eliminate the chance that an unrelated photograph receives a confident disease label, and they can reject genuine photographs of supported crops that look different from the training images (for example cluttered field scenes).",
]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class ValidationService:
    def __init__(self, artifacts_dir, project_root, device="cpu", enabled=True):
        self.dir, self.root, self.device = Path(artifacts_dir), Path(project_root), device
        self.config, self.enabled = {}, bool(enabled)
        cfg = self.dir / "validation_config.json"
        if self.enabled and cfg.is_file():
            try:
                self.config = json.load(open(cfg, encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.error("could not read %s: %s", cfg, exc)
        self._scorers, self._ok, self._clip, self._lock = {}, {}, None, threading.Lock()
        self._gates = {}      # model key -> V3Gates | False (configured but not loadable -> fail closed) | None (not configured)
        self._init_lock, self._clip_failed_at = threading.Lock(), 0.0

    def summary(self):
        """Short status for /api/health (does not hash checkpoints; per-model binding is verified on first use)."""
        return {"enabled": self.enabled, "configured_models": sorted(self.config.get("models", {})),
                "plant_presence_model": (self.config.get("clip") or {}).get("repo"),
                "quality_thresholds": self.config.get("quality"), "thresholds_created": self.config.get("created")}

    # ------------------------------------------------------------------ availability
    def status(self, model_key, checkpoint_path):
        """(usable: bool, reason: str|None). Cached; the checkpoint hash is verified once per model."""
        if model_key in self._ok:
            return self._ok[model_key]
        entry = self.config.get("models", {}).get(model_key)
        if not self.enabled:
            res = (False, "image validation is disabled (PLANTIFY_VALIDATION=off)")
        elif not entry or "quality" not in self.config:
            res = (False, "no validation detectors have been fitted for this model")
        else:
            ckpt = Path(checkpoint_path)
            f = ckpt / "model.safetensors" if ckpt.is_dir() else ckpt
            if not f.is_file():
                res = (False, "checkpoint file not found")
            elif _sha256(f) != entry["checkpoint_sha256"]:
                res = (False, "this checkpoint is not the one the validation detectors were fitted for")
            else:
                res = (True, None)
        self._ok[model_key] = res
        if not res[0]:
            logger.warning("image validation not available for %s: %s", model_key, res[1])
        return res

    def _scorer(self, model_key):
        if model_key in self._scorers:
            return self._scorers[model_key]
        entry = self.config["models"][model_key]
        method, T = entry["method"], entry["temperature"]
        if method.startswith("maha") or method == "cosine":
            state = dict(np.load(self.dir / entry["artifact"]))
            det = S.Mahalanobis.from_state(state) if method.startswith("maha") else S.CosinePrototype.from_state(state)
            fn = lambda feats, logits: float(det.score(feats[None, :])[0])  # noqa: E731
        elif method == "msp":
            fn = lambda feats, logits: float(S.msp(logits[None, :])[0])  # noqa: E731
        elif method == "msp_calibrated":
            fn = lambda feats, logits: float(softmax(logits[None, :] / T, axis=1).max())  # noqa: E731
        elif method == "max_logit":
            fn = lambda feats, logits: float(S.max_logit(logits[None, :])[0])  # noqa: E731
        elif method == "energy":
            fn = lambda feats, logits: float(S.energy(logits[None, :])[0])  # noqa: E731
        else:
            raise ValueError(f"unknown OOD method {method}")
        self._scorers[model_key] = fn
        return fn

    CLIP_RETRY_SECONDS = 30.0

    def _plant_detector(self):
        """The CLIP plant-presence detector, or False if it cannot be loaded right now.

        Construction is serialised (two request threads used to build it concurrently) and a failure is NOT cached forever: it is retried
        after CLIP_RETRY_SECONDS, because a transient CUDA out-of-memory or import race must not disable image validation until restart.
        """
        if self._clip:
            return self._clip
        with self._init_lock:
            if self._clip:
                return self._clip
            if self._clip is False and (time.monotonic() - self._clip_failed_at) < self.CLIP_RETRY_SECONDS:
                return False
            try:
                from ml.ood.plant_presence import PlantPresenceDetector
                self._clip = PlantPresenceDetector(self.device)
            except Exception:  # noqa: BLE001 - the check is skipped (and reported as such) if the model cannot be loaded
                logger.exception("could not load the plant-presence model; that check will be skipped (retry in %.0f s)", self.CLIP_RETRY_SECONDS)
                self._clip, self._clip_failed_at = False, time.monotonic()
        return self._clip

    # ------------------------------------------------------------------ the validation itself
    def view_for(self, model_key):
        """'full' or 'tta_flip': the view the model's policy (temperature, threshold) was fitted on. The prediction must be computed the same way for the measured rates to apply."""
        return (self.config.get("models", {}).get(model_key) or {}).get("view", "full")

    def _gate(self, model_key, entry):
        """Unsupported-image gates (backend/services/domain_gates.py) of a model whose configuration has a gates entry. A configured gate that cannot be loaded makes the model fail closed."""
        if model_key in self._gates:
            return self._gates[model_key]
        g = entry.get("gates")
        res = None
        if g:
            try:
                from backend.services.domain_gates import V3Gates
                from ml.common.labels import crop_of
                from ml.common.plantvillage_data import load_class_mapping
                ap = self.dir.parent / g["assets"]
                if _sha256(ap) != g["assets_sha256"]:
                    raise ValueError("gate assets do not match the hash recorded in the configuration")
                classes, _ = load_class_mapping()
                crops = sorted({crop_of(c) for c in classes})
                res = V3Gates(ap, g["delta_a_crop_agreement"], g["delta_b_class_similarity"], [crops.index(crop_of(c)) for c in classes], g.get("k", 5))
            except Exception as exc:  # noqa: BLE001
                logger.error("gates of %s could not be loaded (%s): predictions of this model are not accepted until fixed", model_key, exc)
                res = False
        self._gates[model_key] = res
        return res

    def validate(self, image, model_key, checkpoint_path, logits, features, predicted_healthy):
        usable, why = self.status(model_key, checkpoint_path)
        if not usable:
            return {"performed": False, "state": None, "accepted": None, "reason": why, "limitations": LIMITATIONS}
        entry, q_th = self.config["models"][model_key], self.config["quality"]
        c_th = self.config.get("clip", {}).get("thresholds")
        T = entry["temperature"]
        logits, features = np.asarray(logits, dtype=np.float64), np.asarray(features, dtype=np.float64)

        sharp, side = sharpness(image), min_side(image)
        q_fail = quality_failures(image, q_th)
        plant = leaf = None
        clip_emb = None
        clip_info = {"performed": False}
        if c_th:
            det = self._plant_detector()
            if det:
                with self._lock:
                    if self._gate(model_key, entry) is not None:      # gated model: the image embedding is needed for the crop-agreement gate
                        clip_emb, clip_probs = det.embed_and_probs([image])
                        g = group_scores(clip_probs)
                    else:
                        g = det.scores([image])
                plant, leaf = float(g["plant"][0]), float(g["leaf"][0])
                clip_info = {"performed": True, "model": "openai/clip-vit-base-patch32 (zero-shot, pretrained, not modified)",
                             "plant_prob": plant, "leaf_prob": leaf, "plant_threshold": c_th["plant_prob"], "leaf_threshold": c_th["leaf_prob"],
                             "passed": plant >= c_th["plant_prob"]}
        ood = self._scorer(model_key)(features, logits)
        cal = float(softmax(logits / T).max())
        thresholds = {"plant_prob": (c_th or {}).get("plant_prob", 0.0), "leaf_prob": (c_th or {}).get("leaf_prob", 0.0),
                      "ood": entry["thresholds"]["ood"], "confidence": entry["thresholds"]["confidence"]}
        state, reason = D.decide(quality_failures=q_fail, plant_prob=plant, leaf_prob=leaf, ood_score=ood, calibrated_confidence=cal,
                                 predicted_healthy=predicted_healthy, thresholds=thresholds)
        gate_info = None
        gate = self._gate(model_key, entry)
        if gate is not None and state in D.ACCEPTED_STATES:      # the gates only ever turn an accepted prediction into UNCERTAIN_PREDICTION
            if gate is False or clip_emb is None:
                state, reason = D.UNCERTAIN_PREDICTION, "safety_gate_unavailable"
            else:
                pred = int(np.argmax(logits))
                ok_g, gate_info, g_reasons = gate.check(clip_emb[0], features, pred)
                if not ok_g:
                    state, reason = D.UNCERTAIN_PREDICTION, ",".join(g_reasons)
        return {
            "performed": True, "state": state, "accepted": state in D.ACCEPTED_STATES, "reason": reason,
            "level": "full" if clip_info["performed"] else "without_plant_presence_check",
            "checks": {
                "readable": {"passed": True},
                "quality": {"passed": not q_fail, "failures": q_fail, "min_side": side, "min_side_threshold": q_th["min_side"],
                            "sharpness": sharp, "sharpness_threshold": q_th["min_sharpness"]},
                "plant_presence": clip_info,
                "domain": {"method": entry["method"], "score": ood, "threshold": entry["thresholds"]["ood"],
                           "passed": ood >= entry["thresholds"]["ood"], "operating_point": entry["operating_point"]},
                "safety_gates": ({"performed": True, **gate_info} if gate_info else {"performed": False}),
                "uncertainty": {"calibrated_confidence": cal, "temperature": T, "threshold": entry["thresholds"]["confidence"],
                                "passed": cal >= entry["thresholds"]["confidence"]},
            },
            "limitations": LIMITATIONS,
        }
