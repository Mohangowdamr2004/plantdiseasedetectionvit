"""
Regression tests for the HTTP 500 / stuck-503 failures reproduced on 2026-11-15 against the real threaded server:

  * `ImportError: cannot import name 'AutoModel' from 'transformers'` (lazy-import race between parallel first requests) -> HTTP 500
  * every model stayed resident on a 4 GB GPU with no eviction and parallel forward passes -> CUDA OOM -> every later request 503
  * a failed CLIP load was cached forever, so one transient failure disabled image analysis until restart

These tests use random-weight fixture models and fake objects: they test plumbing and concurrency safety, NOT accuracy.
"""

import concurrent.futures as cf
import threading
import time

import pytest
import torch

from backend.services.model_registry import GpuMemoryExhausted, ModelRegistry, run_with_gpu_recovery
from backend.services.validation_service import ValidationService
from backend.utils.warmup import preload_ml_imports
from tests.conftest import make_image_bytes


def test_preload_imports_everything_it_needs():
    assert preload_ml_imports() == []


def test_parallel_predictions_all_succeed(client):
    """Many simultaneous requests for different models (the Compare page does this) must neither 500 nor 503."""
    def one(i):
        model = ["vit", "mobilenetv2", "cnn"][i % 3]
        r = client.post("/api/disease/predict", data={"image": (make_image_bytes(), "a.jpg"), "model": model, "explain": "true"},
                        content_type="multipart/form-data")
        return r.status_code
    with cf.ThreadPoolExecutor(8) as ex:
        codes = list(ex.map(one, range(24)))
    assert set(codes) == {200}, codes


def test_inference_lock_serialises_forward_passes(app):
    reg = app.extensions["plantify"]["registry"]
    active, peak, lock = 0, 0, threading.Lock()

    def fn():
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return True

    with cf.ThreadPoolExecutor(8) as ex:
        assert all(ex.map(lambda _: run_with_gpu_recovery(reg, fn), range(16)))
    assert peak == 1


def test_oom_is_retried_once_after_freeing_the_gpu(app):
    reg = app.extensions["plantify"]["registry"]
    calls = {"n": 0, "released": 0}
    reg.release_gpu_cache = lambda: calls.__setitem__("released", calls["released"] + 1)

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return "ok"

    assert run_with_gpu_recovery(reg, flaky) == "ok"
    assert calls == {"n": 2, "released": 1}


def test_persistent_oom_is_a_clean_503_not_a_500(app):
    reg = app.extensions["plantify"]["registry"]
    reg.release_gpu_cache = lambda: None

    def always():
        raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    with pytest.raises(GpuMemoryExhausted):
        run_with_gpu_recovery(reg, always)
    # and through the HTTP layer
    svc = app.extensions["plantify"]["predictor"]
    svc._predict = lambda *a, **k: always()
    r = app.test_client().post("/api/disease/predict", data={"image": (make_image_bytes(), "a.jpg"), "model": "cnn"},
                               content_type="multipart/form-data")
    assert r.status_code == 503
    assert r.get_json()["error"]["code"] in {"model_error", "gpu_memory_exhausted"}


def test_registry_evicts_least_recently_used_when_over_budget(fixture_models, app):
    cfg = dict(app.config)
    cfg["DEVICE"] = "cpu"
    reg = ModelRegistry(cfg)
    reg.device = torch.device("cuda")          # exercise the budget logic; models themselves stay on the CPU in this test
    reg.vram_budget_bytes = 1                  # anything resident is over budget
    a = reg.get("cnn")
    reg.get("mobilenetv2")
    assert list(reg._loaded) == ["mobilenetv2"], "the previously loaded model must have been evicted"
    assert a is not None
    reg.get("cnn")
    assert list(reg._loaded) == ["cnn"]


def test_failed_plant_detector_is_retried_not_cached_forever(tmp_path, monkeypatch):
    import ml.ood.plant_presence as pp

    state = {"n": 0}

    class Flaky:
        def __init__(self, device):
            state["n"] += 1
            if state["n"] == 1:
                raise RuntimeError("transient failure (simulated)")

    monkeypatch.setattr(pp, "PlantPresenceDetector", Flaky)
    v = ValidationService(tmp_path, tmp_path, device="cpu", enabled=True)
    v.CLIP_RETRY_SECONDS = 0.05
    assert v._plant_detector() is False
    assert v._plant_detector() is False            # inside the back-off window: no hammering of a failing load
    assert state["n"] == 1
    time.sleep(0.1)
    assert isinstance(v._plant_detector(), Flaky)  # recovered without a server restart
    assert state["n"] == 2


def test_plant_detector_is_built_once_under_concurrency(tmp_path, monkeypatch):
    import ml.ood.plant_presence as pp

    built = []

    class Slow:
        def __init__(self, device):
            time.sleep(0.05)
            built.append(1)

    monkeypatch.setattr(pp, "PlantPresenceDetector", Slow)
    v = ValidationService(tmp_path, tmp_path, device="cpu", enabled=True)
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda _: v._plant_detector(), range(8)))
    assert len(built) == 1
