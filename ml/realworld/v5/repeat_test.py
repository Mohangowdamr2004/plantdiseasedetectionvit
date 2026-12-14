"""
repeat_test.py -- repeated and concurrent requests against the RUNNING backend for the two main models (final run, 2026-11-16).

  1. REPEATED INFERENCE: the same photograph sent N times to /api/disease/predict for each main model, sequentially: every response must be HTTP 200, and the candidate class
     and calibrated score must be IDENTICAL across repeats (determinism); latency and GPU memory are recorded before / after (a leak would show as growth).
  2. REPEATED API REQUESTS: /api/health, /api/models and /api/chatbot/ask N times.
  3. CONCURRENCY: M mixed requests (single-model x 2 models, evidence analysis, chatbot) from W threads; any 5xx or non-JSON answer is a failure.
Development photographs only. Writes ml/reports/final_run/repeat_test.json.
    python -m ml.realworld.v5.repeat_test --base http://127.0.0.1:5000 --repeats 15 --concurrent 36 --workers 4
"""
import argparse
import csv
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from ml.common.plantvillage_data import PROJECT_ROOT

PART = PROJECT_ROOT / "ml" / "realworld" / "data_v3" / "partitions_v3.csv"
OUT = PROJECT_ROOT / "ml" / "reports" / "final_run" / "repeat_test.json"
MODELS = ("vit_rw_v3", "mobilenetv2_rw_v3")
H = {"X-Client-Id": "repeat-test-client-01"}


def gpu():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def post_image(base, path, endpoint, model=None):
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        r = requests.post(base + endpoint, files={"image": ("x.jpg", f, "image/jpeg")}, data=({"model": model} if model else {}), headers=H, timeout=300)
    return r, (time.perf_counter() - t0) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:5000")
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--concurrent", type=int, default=36)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(PART, encoding="utf-8")) if r["role"] == "dev_test"]
    rows.sort(key=lambda r: hashlib.sha256(r["path"].encode()).hexdigest())
    photos = [str(PROJECT_ROOT / r["path"]) for r in rows[:8]]
    res = {"gpu_mib_before": gpu(), "repeated_inference": {}, "repeated_api": {}, "concurrency": {}}

    for m in MODELS:
        outs, lat = [], []
        for _ in range(a.repeats):
            r, ms = post_image(a.base, photos[0], "/api/disease/predict", m)
            lat.append(ms)
            d = r.json().get("data", {}) if r.status_code == 200 else {}
            c = (d.get("candidates") or [{}])[0] if not d.get("prediction") else d["prediction"]
            outs.append((r.status_code, c.get("raw_label"), round(c.get("calibrated_score", c.get("confidence", -1)), 6)))
        res["repeated_inference"][m] = {"n": a.repeats, "http_200": sum(o[0] == 200 for o in outs), "identical_outputs": len(set(outs)) == 1, "output": outs[0],
                                        "latency_ms": {"first": round(lat[0], 1), "median_rest": round(float(np.median(lat[1:])), 1), "max": round(max(lat), 1)}}
        print(m, res["repeated_inference"][m], flush=True)
    res["gpu_mib_after_repeated_inference"] = gpu()

    # V6: the fused analysis endpoint -- same photograph repeatedly, with and without the two explanation maps
    for label, extra in (("analysis_fused", {}), ("analysis_fused_with_maps", {"explain": "true"})):
        outs, lat = [], []
        for _ in range(max(5, a.repeats // 3)):
            t0 = time.perf_counter()
            with open(photos[1], "rb") as f:
                r = requests.post(a.base + "/api/disease/analyze", files={"image": ("x.jpg", f, "image/jpeg")}, data=extra, headers=H, timeout=300)
            lat.append((time.perf_counter() - t0) * 1000)
            d = r.json().get("data", {}) if r.status_code == 200 else {}
            c = d.get("candidate") or {}
            outs.append((r.status_code, d.get("status"), c.get("raw_label"), round(c.get("calibrated_confidence", -1), 6), tuple(sorted((d.get("explanations") or {}).keys()))))
        res["repeated_inference"][label] = {"n": len(outs), "http_200": sum(o[0] == 200 for o in outs), "identical_outputs": len(set(outs)) == 1, "output": outs[0],
                                            "latency_ms": {"first": round(lat[0], 1), "median_rest": round(float(np.median(lat[1:])), 1), "max": round(max(lat), 1)}}
        print(label, res["repeated_inference"][label], flush=True)
    res["gpu_mib_after_repeated_analysis"] = gpu()

    for name, fn in (("health", lambda: requests.get(a.base + "/api/health", timeout=30)), ("models", lambda: requests.get(a.base + "/api/models", timeout=30)),
                     ("chatbot", lambda: requests.post(a.base + "/api/chatbot/ask", json={"question": "How can it be prevented?", "context_label": "Tomato___Early_blight"}, timeout=60))):
        codes = [fn().status_code for _ in range(a.repeats * 2)]
        res["repeated_api"][name] = {"n": len(codes), "http_200": sum(c == 200 for c in codes)}
    print(res["repeated_api"], flush=True)

    jobs = []
    for i in range(a.concurrent):
        p = photos[i % len(photos)]
        k = i % 4
        jobs.append((p, "/api/disease/predict", MODELS[0]) if k == 0 else (p, "/api/disease/predict", MODELS[1]) if k == 1 else (p, "/api/disease/analyze", None) if k == 2 else (None, "/api/chatbot/ask", None))

    def run(j):
        p, ep, m = j
        try:
            if p is None:
                r = requests.post(a.base + ep, json={"question": "What causes it?", "context_label": "Tomato___Early_blight"}, timeout=300)
                ms = 0
            else:
                r, ms = post_image(a.base, p, ep, m)
            ok_json = isinstance(r.json(), dict)
            return r.status_code, ok_json, ep
        except Exception as e:  # noqa: BLE001
            return -1, False, f"{ep}: {type(e).__name__}"
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.workers) as ex:
        out = list(ex.map(run, jobs))
    res["concurrency"] = {"requests": len(out), "workers": a.workers, "http_200": sum(o[0] == 200 for o in out), "server_errors_5xx": sum(o[0] >= 500 for o in out),
                          "non_json_or_exception": sum((not o[1]) for o in out), "other_codes": sorted({o[0] for o in out if o[0] not in (200,)}), "wall_seconds": round(time.perf_counter() - t0, 1)}
    res["gpu_mib_after"] = gpu()
    print(res["concurrency"], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
