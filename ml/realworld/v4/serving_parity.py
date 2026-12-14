"""
serving_parity.py (Priority 4) -- is the served prediction the evaluated prediction? 24 real development photographs (seeded sample of v3_dev_test, plus 6 from the independent unsupported-crop test set) are POSTed to the
RUNNING backend (/api/disease/predict, model vit_rw_v3 and mobilenetv2_rw_v3); the served label, calibrated confidence and state are compared with the offline values computed from the cached features of the same files
(same checkpoint, same temperature, same thresholds). Differences larger than numerical noise would mean a preprocessing / model-selection mismatch between serving and evaluation.
    python -m ml.realworld.v4.serving_parity --base http://127.0.0.1:5000
"""
import argparse
import json
import random

import numpy as np
import requests

from ml.realworld.v3 import evaluate_v3 as E
from ml.realworld.v4 import fit_gates as G

OUT = G.OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:5000")
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    rows, bad = [], []
    for tag, key in (("vit_v3", "vit_rw_v3"), ("mnv2_v3", "mobilenetv2_rw_v3")):
        pol = json.load(open(E.REP / f"policy_{tag}.json"))
        gp = json.load(open(OUT / f"gate_policy_{tag}.json"))
        sc = G.Scores(pol["models"][0])
        _, data = G.load_all(tag, sc)
        rnd = random.Random(11)
        picks = [("v3_dev_test", i) for i in rnd.sample(range(len(data["v3_dev_test"]["y"])), a.n)] + [("v4_unsupcrop_test", i) for i in rnd.sample(range(len(data["v4_unsupcrop_test"]["y"])), 6)]
        for name, i in picks:
            d = data[name]
            path = d["paths"][i]
            r = requests.post(a.base + "/api/disease/predict", files={"image": ("x.jpg", open(path, "rb"), "image/jpeg")}, data={"model": key, "explain": "false"}, headers={"X-Client-Id": "parity-check-client-01"}, timeout=120)
            assert r.status_code == 200, (r.status_code, r.text[:200], path)
            j = r.json()["data"]
            v = j["validation"]
            conf_served = v["checks"]["uncertainty"]["calibrated_confidence"]
            off_state = d["st"][i]
            off_conf = float(d["conf"][i])
            gate_ok = bool((d["a"][i] >= gp["delta_a_crop_agreement"]) and (d["b"][i] >= gp["delta_b_class_similarity"]))
            off_accept = (off_state == "CONFIRMED") and gate_ok
            served_label = (j.get("prediction") or {}).get("label") or (j.get("candidates") or [{}])[0].get("raw_label") if (j.get("prediction") or j.get("candidates")) else None
            rows.append({"model": key, "set": name, "file": path.split("\\")[-1], "offline_conf": off_conf, "served_conf": conf_served, "abs_diff": abs(off_conf - conf_served), "offline_accepted": bool(off_accept),
                         "served_accepted": bool(v["accepted"]), "served_state": v["state"], "gate_a": v["checks"]["safety_gates"].get("crop_agreement"), "offline_a": float(d["a"][i])})
            if abs(off_conf - conf_served) > 0.02 or bool(v["accepted"]) != off_accept:
                bad.append(rows[-1])
    json.dump(rows, open(OUT / "serving_parity.json", "w"), indent=1)
    diffs = np.array([r["abs_diff"] for r in rows])
    print(f"{len(rows)} requests; |offline - served calibrated confidence|: max {diffs.max():.4f}, median {np.median(diffs):.4f}; accept/reject agrees in {sum(r['offline_accepted'] == r['served_accepted'] for r in rows)}/{len(rows)}")
    print("mismatches (> 0.02 confidence or different accept decision):", len(bad))
    for b in bad[:8]:
        print("  ", b)


if __name__ == "__main__":
    main()
