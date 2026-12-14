"""
stress_test.py (Priority 5) -- concurrent inference against the RUNNING backend with real photographs: every available single-model key x N images fired from a thread pool, plus concurrent
image-aware analyses. Reports status codes (any 5xx is a failure), wall time, latency percentiles and GPU memory before / after.
    python -m ml.realworld.v4.stress_test --base http://127.0.0.1:5000 --workers 6 --images 6
"""
import argparse
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.v3 import evaluate_v3 as E

OUT = PROJECT_ROOT / "ml" / "reports" / "realworld_v4"


def gpu():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:5000")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--images", type=int, default=6)
    ap.add_argument("--analyses", type=int, default=6)
    a = ap.parse_args()
    health = requests.get(a.base + "/api/health", timeout=30).json()["data"]
    models = [m for m in health["image_validation"]["configured_models"]] if "configured_models" in health.get("image_validation", {}) else []
    avail = requests.get(a.base + "/api/models", timeout=30).json()["data"]
    keys = [m["key"] for m in (avail["models"] if isinstance(avail, dict) and "models" in avail else avail) if m.get("available")]
    pol = json.load(open(E.REP / "policy_vit_v3.json"))
    d = E.load("v3_dev_test", pol["models"], pol["view"])
    rnd = random.Random(3)
    imgs = [d["paths"][i] for i in rnd.sample(range(len(d["paths"])), a.images)]
    jobs = [("predict", k, p) for k in keys for p in imgs] + [("analyze", None, p) for p in imgs[:a.analyses]]
    rnd.shuffle(jobs)
    g0 = gpu()

    def run(job):
        kind, key, path = job
        t = time.perf_counter()
        try:
            with open(path, "rb") as fh:
                if kind == "predict":
                    r = requests.post(a.base + "/api/disease/predict", files={"image": ("x.jpg", fh, "image/jpeg")}, data={"model": key, "explain": "false"}, headers={"X-Client-Id": "stress-client-0001"}, timeout=600)
                else:
                    r = requests.post(a.base + "/api/disease/analyze", files={"image": ("x.jpg", fh, "image/jpeg")}, data={"explain": "false"}, headers={"X-Client-Id": "stress-client-0001"}, timeout=600)
            return kind, key, r.status_code, time.perf_counter() - t
        except Exception as exc:  # noqa: BLE001
            return kind, key, "EXC " + type(exc).__name__, time.perf_counter() - t
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(run, jobs))
    wall = time.perf_counter() - t0
    codes = {}
    for _, _, c, _ in res:
        codes[str(c)] = codes.get(str(c), 0) + 1
    lat = np.array([r[3] for r in res])
    server_errors = sum(1 for r in res if str(r[2]).startswith("5") or str(r[2]).startswith("EXC"))
    summary = {"models_tested": keys, "requests": len(res), "workers": a.workers, "status_codes": codes, "server_errors": server_errors, "wall_seconds": round(wall, 1),
               "latency_s": {"median": round(float(np.median(lat)), 2), "p95": round(float(np.percentile(lat, 95)), 2), "max": round(float(lat.max()), 2)}, "gpu_mb_before": g0, "gpu_mb_after": gpu()}
    json.dump(summary, open(OUT / "stress_test.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
