"""
model_registry.py
-----------------
Lazy, thread-safe loading of the image classifiers listed in backend/model_registry.json.
Models are loaded from existing checkpoints only -- nothing is trained or downloaded here.

A model is "available" iff its checkpoint exists. It is "loadable" iff its class order also
matches ml/data/class_mapping.json (guards against serving a model with a shifted label map).
"""

import gc
import json
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import torch

logger = logging.getLogger(__name__)
# which explanation technique applies to which architecture (see backend/services/explainability_service.py)
EXPLANATION_METHOD = {"vit": "attention_rollout", "mobilenetv2": "grad_cam", "cnn": "grad_cam"}


class GpuMemoryExhausted(RuntimeError):
    """CUDA ran out of memory even after evicting other models and clearing the allocator cache (routes answer 503, not 500)."""


def run_with_gpu_recovery(registry, fn, *args, **kwargs):
    """Runs one inference under the registry's inference lock; on CUDA OOM frees GPU memory and retries once."""
    with registry.inference_lock:
        try:
            return fn(*args, **kwargs)
        except torch.OutOfMemoryError:
            logger.warning("CUDA out of memory during inference; clearing the GPU and retrying once")
            registry.release_gpu_cache()
            try:
                return fn(*args, **kwargs)
            except torch.OutOfMemoryError as exc:
                registry.release_gpu_cache()
                raise GpuMemoryExhausted("the GPU ran out of memory; please retry in a moment") from exc


@dataclass
class LoadedModel:
    key: str
    kind: str                      # vit | mobilenetv2 | cnn
    model: object
    classes: list
    image_size: int
    mean: list
    std: list
    device: torch.device
    processor: object = None       # HF image processor (vit only)
    meta: dict = field(default_factory=dict)

    def logits(self, x):
        """x: float tensor (N,3,H,W) already normalised, on self.device."""
        if self.kind == "vit":
            return self.model(pixel_values=x).logits
        return self.model(x)


class ModelRegistry:
    def __init__(self, config):
        self.cfg = config
        self.root = Path(config["PROJECT_ROOT"])
        spec = json.load(open(config["MODEL_REGISTRY_FILE"], encoding="utf-8"))
        self.default_key = spec.get("default", "vit")
        self.specs = spec["models"]
        self.reference_classes = json.load(open(config["CLASS_MAPPING_FILE"], encoding="utf-8"))["classes"]
        self._loaded = OrderedDict()      # least recently used first
        self._errors = {}
        self._lock = threading.Lock()
        # One forward pass at a time. The GPU in the target machine has ~2.3 GiB usable, so parallel requests multiply activation memory
        # and used to exhaust it (reproduced 2026-11-15); services take this re-entrant lock around every inference.
        self.inference_lock = threading.RLock()
        self.device = self._pick_device(config["DEVICE"])
        # Resident-weight budget (MiB) for classifiers on the GPU; the least recently used model is evicted when it is exceeded.
        # Evicted models are simply reloaded from their (unchanged) checkpoint on the next request.
        self.vram_budget_bytes = int(float(config.get("MODEL_VRAM_BUDGET_MB", 1100)) * 1024 * 1024)

    @staticmethod
    def _pick_device(pref):
        if pref == "cpu":
            return torch.device("cpu")
        if pref == "cuda":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- introspection -------------------------------------------------------
    def checkpoint_path(self, key):
        return self.root / self.specs[key]["path"]

    def is_available(self, key):
        return key in self.specs and self.checkpoint_path(key).exists()

    def describe(self, key):
        s = self.specs[key]
        avail = self.is_available(key)
        out = {"key": key, "label": s["label"], "kind": s["kind"], "role": s["role"],
               "description": s["description"], "available": avail,
               "supports_explanation": s["kind"] in EXPLANATION_METHOD, "explanation_method": EXPLANATION_METHOD.get(s["kind"]),
               "default": key == self.default_key,
               "main_workflow": bool(s.get("main_workflow", False)), "archived": bool(s.get("archived", s["kind"] == "cnn")),
               "workflow_role": s.get("workflow"),
               "checkpoint": s["path"]}
        if not avail:
            out["unavailable_reason"] = "checkpoint not found (model has not been trained/evaluated yet)"
        elif key in self._errors:
            out["available"] = False
            out["unavailable_reason"] = self._errors[key]
        return out

    def list_models(self, include_all=True):
        """include_all=False: only the main demonstration workflow (ViT-B/16 primary + MobileNetV2 secondary); the other checkpoints stay loadable by key."""
        rows = [self.describe(k) for k in self.specs]
        if include_all or not any(r["main_workflow"] for r in rows):      # a registry that declares no main workflow lists everything
            return rows
        return [r for r in rows if r["main_workflow"]]

    # ---- loading -------------------------------------------------------------
    def get(self, key):
        """Returns a LoadedModel or raises KeyError (unknown) / FileNotFoundError / ValueError."""
        if key not in self.specs:
            raise KeyError(key)
        with self._lock:
            if key in self._loaded:
                self._loaded.move_to_end(key)
                return self._loaded[key]
            if not self.is_available(key):
                raise FileNotFoundError(f"checkpoint for '{key}' not found at {self.specs[key]['path']}")
            try:
                try:
                    lm = self._load(key)
                except torch.OutOfMemoryError:
                    # transient: free every other resident model once and retry; never recorded as a permanent error
                    logger.warning("CUDA out of memory while loading %s; evicting resident models and retrying once", key)
                    self._evict(keep=())
                    lm = self._load(key)
            except torch.OutOfMemoryError:
                raise
            except Exception as exc:  # noqa: BLE001 - recorded, surfaced as 503 by the route
                self._errors[key] = f"{type(exc).__name__}: {exc}"
                raise
            self._errors.pop(key, None)
            self._loaded[key] = lm
            self._enforce_budget(keep=key)
            return lm

    # ---- GPU residency -------------------------------------------------------
    @staticmethod
    def _weight_bytes(lm):
        return sum(p.numel() * p.element_size() for p in lm.model.parameters())

    def _evict(self, keep=()):
        for k in [k for k in self._loaded if k not in keep]:
            del self._loaded[k]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _enforce_budget(self, keep):
        """Evict least-recently-used models (never `keep`) while the resident weights exceed the budget (GPU only)."""
        if self.device.type != "cuda":
            return
        while len(self._loaded) > 1 and sum(self._weight_bytes(m) for m in self._loaded.values()) > self.vram_budget_bytes:
            victim = next(k for k in self._loaded if k != keep)
            logger.info("evicting model %s from the GPU (resident-weight budget %.0f MiB)", victim, self.vram_budget_bytes / 2**20)
            del self._loaded[victim]
            gc.collect()
            torch.cuda.empty_cache()

    def release_gpu_cache(self):
        """Called after a CUDA OOM during inference: drop cached allocator blocks and every model but the default."""
        with self._lock:
            self._evict(keep=(self.default_key,))

    def _load(self, key):
        spec = self.specs[key]
        path = self.checkpoint_path(key)
        logger.info("loading model %s from %s on %s", key, path, self.device)
        if spec["kind"] == "vit":
            from ml.vit.vit_model import load_vit
            model, processor, classes = load_vit(path, device=self.device, eager_attention=True)
            lm = LoadedModel(key, "vit", model, classes, processor.size["height"], list(processor.image_mean),
                             list(processor.image_std), self.device, processor)
        else:
            from ml.common.checkpoint import load_checkpoint
            model, info = load_checkpoint(path, device=self.device)
            if info["arch"] != spec["kind"]:
                raise ValueError(f"checkpoint arch {info['arch']} != registry kind {spec['kind']}")
            classes = info["classes"]
            lm = LoadedModel(key, spec["kind"], model, classes, info["image_size"], info["mean"], info["std"],
                             self.device, None, info.get("meta", {}))
        if list(classes) != list(self.reference_classes):
            raise ValueError("class order does not match ml/data/class_mapping.json; refusing to serve this model")
        return lm
