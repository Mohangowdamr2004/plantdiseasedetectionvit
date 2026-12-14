"""
pick_qa_images.py -- real photographs for the v3 browser QA, chosen from the cached predictions of ViT v3 (the serving primary model) under the final v3 policy + gates:
  confirmed_disease / confirmed_healthy   CONFIRMED after the gates and correct (development set v3_dev_test; these are demonstration inputs, NOT an accuracy measurement)
  uncertain_low_confidence                not rejected, below tau
  gate_veto_crop                          would be CONFIRMED by confidence, vetoed by the crop-agreement gate (an unsupported-crop photograph from the independent crop test set)
  gate_veto_similarity                    would be CONFIRMED by confidence, vetoed by the class-similarity gate
Writes ml/reports/realworld_v4/qa_images.json (absolute paths). The browser QA verifies the real stack's answer for each, so a mismatch between this offline choice and the service is itself reported.
    python -m ml.realworld.v4.pick_qa_images
"""
import json

import numpy as np

from ml.realworld.v3 import evaluate_v3 as E
from ml.realworld.v4 import fit_gates as G


def main():
    gp = json.load(open(G.OUT / "gate_policy_vit_v3.json"))
    da, db = gp["delta_a_crop_agreement"], gp["delta_b_class_similarity"]
    pol0 = json.load(open(E.REP / "policy_vit_v3.json"))
    sc = G.Scores(pol0["models"][0])
    _, data = G.load_all("vit_v3", sc)
    out = {}
    d = data["v3_dev_test"]
    final = G.confirmed(d, da, db)
    ok = d["pred"] == d["y"]
    healthy = np.array([E.CLASSES[p].endswith("___healthy") for p in d["pred"]])
    for key, sel in (("confirmed_disease", final & ok & ~healthy), ("confirmed_healthy", final & ok & healthy)):
        idx = np.where(sel)[0]
        # prefer a field photograph of a class with a knowledge-base document and a middling-high confidence (not the extreme)
        i = idx[np.argsort(-d["conf"][idx])][len(idx) // 4]
        out[key] = {"path": d["paths"][i], "label": E.CLASSES[d["pred"][i]], "confidence": float(d["conf"][i]), "source": d["dataset"][i]}
    sel = np.where((d["st"] == "UNCERTAIN") & (d["conf"] > 0.55) & (d["conf"] < 0.8))[0]
    i = sel[len(sel) // 2]
    out["uncertain_low_confidence"] = {"path": d["paths"][i], "label": E.CLASSES[d["pred"][i]], "confidence": float(d["conf"][i]), "true": E.CLASSES[d["y"][i]]}
    n = data["v4_unsupcrop_test"]
    sel = np.where((n["st"] == "CONFIRMED") & (n["a"] < da))[0]
    if len(sel):
        i = sel[0]
        out["gate_veto_crop"] = {"path": n["paths"][i], "predicted": E.CLASSES[n["pred"][i]], "confidence": float(n["conf"][i]), "crop_agreement": float(n["a"][i]), "dataset": n["dataset"][i]}
    for name in ("unsup_test", "v3_dev_test", "unrel_test"):
        m = data[name]
        sel = np.where((m["st"] == "CONFIRMED") & (m["a"] >= da) & (m["b"] < db))[0]
        if len(sel):
            i = sel[0]
            out["gate_veto_similarity"] = {"path": m["paths"][i], "predicted": E.CLASSES[m["pred"][i]], "confidence": float(m["conf"][i]), "class_similarity": float(m["b"][i]), "set": name}
            break
    json.dump(out, open(G.OUT / "qa_images.json", "w"), indent=1)
    for k, v in out.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else (vv[-60:] if kk == "path" else vv)) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
