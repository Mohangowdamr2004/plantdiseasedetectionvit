"""latency.py -- batch-1 latency (CPU and GPU, median of 30 runs after 5 warm-up runs) and inference GPU memory of the original and the real-world checkpoints. Read-only.
    python -m ml.realworld.latency"""
import json
import statistics
import time

import torch

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.evaluation.evaluate_model import load_for_eval
from ml.realworld.extract import MODELS
from ml.realworld.evaluate_models import REPORTS


def bench(fn, x, dev, n=30, warm=5):
    with torch.no_grad():
        for _ in range(warm):
            fn(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            fn(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


def main():
    out = {}
    for mid, (kind, ck) in MODELS.items():
        r = {}
        for dev_name in ("cpu", "cuda"):
            if dev_name == "cuda" and not torch.cuda.is_available():
                continue
            dev = torch.device(dev_name)
            if dev_name == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            fn, model, info = load_for_eval(kind, PROJECT_ROOT / ck, dev)
            x = torch.randn(1, 3, info["image_size"], info["image_size"], device=dev)
            r[f"latency_ms_{dev_name}"] = round(bench(fn, x, dev), 1)
            if dev_name == "cuda":
                r["gpu_peak_inference_mib"] = torch.cuda.max_memory_allocated() // 2**20
            r["parameters"] = info["params"]
            del fn, model
        out[mid] = r
        print(mid, r, flush=True)
    (REPORTS / "latency.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
