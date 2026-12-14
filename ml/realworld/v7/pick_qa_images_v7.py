"""
pick_qa_images_v7.py -- real photographs for the V7 browser QA, chosen with the SERVED rule (crop-view fusion, tau, tier rule = ml.realworld.v7.tiers = AnalysisService._tier):
  confirmed_disease / confirmed_healthy   the V6 pick is kept when it is still CONFIRMED and correct under the served rule, otherwise replaced
  probable                                tier PROBABLE, prediction correct, fused confidence 0.65-0.9
  uncertain_low_confidence                tier UNCERTAIN with fused confidence 0.2-0.4
  gate_veto_crop / gate_veto_similarity   fused confidence >= tau but a veto-only safety gate stops it (independent unsupported-crop / unsupported-condition photographs)
All other entries are copied from ml/reports/v6/qa_images_v6.json.  Writes ml/reports/v7/qa_images_v7.json.
    python -m ml.realworld.v7.pick_qa_images_v7
"""
import json

import numpy as np

from backend.services.domain_gates import V3Gates
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.evaluate_models import CLASSES, CLS_CROP
from ml.realworld.v6.policy_fused import G
from ml.realworld.v6.posthoc import CFG, VIT
from ml.realworld.v7 import tiers as TI
from ml.realworld.v7.analyze_tta import load_served


def main():
    gates = V3Gates(PROJECT_ROOT / "backend" / G["assets"], G["delta_a_crop_agreement"], G["delta_b_class_similarity"], CLS_CROP, k=G["k"])
    tau = CFG["fusion"]["tau"]
    D, z = load_served("v3_dev_test")
    S = TI.decide(D, gates, z)
    t = TI.tiers(S, CFG["tiers"]["probable_min_confidence"])
    out = json.load(open(PROJECT_ROOT / "ml/reports/v6/qa_images_v6.json", encoding="utf-8"))
    paths = [str(p) for p in D["paths"]]

    def entry(i, **kw):
        return {"path": paths[i], "label": CLASSES[S["pred"][i]], "confidence": float(S["conf"][i]), "true": CLASSES[D["y"][i]], "source": str(D["src"][i]), "tier_under_served_rule": str(t[i]), **kw}

    for k in ("confirmed_disease", "confirmed_healthy"):
        old = out[k]["path"]
        j = paths.index(old) if old in paths else None
        healthy = k.endswith("healthy")
        if j is not None and t[j] == "CONFIRMED" and S["pred"][j] == D["y"][j]:
            out[k] = entry(j, kept_from_v6=True)
        else:
            cand = [i for i in np.argsort(-S["conf"]) if t[i] == "CONFIRMED" and S["pred"][i] == D["y"][i] and CLASSES[D["y"][i]].endswith("healthy") == healthy]
            out[k] = entry(int(cand[len(cand) // 3]), kept_from_v6=False)
    cand = [i for i in np.argsort(-S["conf"]) if t[i] == "PROBABLE" and S["pred"][i] == D["y"][i] and 0.65 <= S["conf"][i] <= 0.9]
    out["probable"] = entry(int(cand[len(cand) // 2]))
    cand = [i for i in np.argsort(S["conf"]) if t[i] == "UNCERTAIN" and 0.2 < S["conf"][i] < 0.4]
    out["uncertain_low_confidence"] = entry(int(cand[len(cand) // 2]))
    # gate vetoes under the served rule
    for name, key in (("v4_unsupcrop_test", "gate_veto_crop"), ("unsup_test", "gate_veto_similarity"), ("unrel_test", "gate_veto_similarity")):
        Dn, zn = load_served(name)
        Sn = TI.decide(Dn, gates, zn)
        for i in np.argsort(-Sn["conf"]):
            if Sn["rej"][i] or Sn["conf"][i] < tau:
                continue
            a = gates.crop_agreement(Dn["clip_emb"][i], int(Sn["pred"][i]))
            b = gates.class_similarity(Dn[VIT + "_feat"][i], int(Sn["pred"][i]))
            if key == "gate_veto_crop" and a < G["delta_a_crop_agreement"] and key not in out.get("_picked", []):
                out[key] = {"path": str(Dn["paths"][i]), "predicted": CLASSES[Sn["pred"][i]], "confidence": float(Sn["conf"][i]), "crop_agreement": float(a), "dataset": str(Dn["src"][i]), "rule": "served"}
                out.setdefault("_picked", []).append(key)
                break
            if key == "gate_veto_similarity" and a >= G["delta_a_crop_agreement"] and 0.3 < b < G["delta_b_class_similarity"] and key not in out.get("_picked", []):
                out[key] = {"path": str(Dn["paths"][i]), "predicted": CLASSES[Sn["pred"][i]], "confidence": float(Sn["conf"][i]), "class_similarity": float(b), "set": name, "rule": "served"}
                out.setdefault("_picked", []).append(key)
                break
    out.pop("_picked", None)
    (PROJECT_ROOT / "ml/reports/v7/qa_images_v7.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "path"} for k, v in out.items() if isinstance(v, dict)}, indent=1)[:2600])


if __name__ == "__main__":
    main()
