"""
pick_qa_images_v6.py -- real photographs for the browser QA under the SERVED fused rule (V6). The earlier picker chose gate-veto photographs for the ViT-only rule; with the fused rule
the fused confidence of those two photographs no longer reaches the threshold, so they no longer exercise the gates.  Here:
  gate_veto_crop         fused confidence >= tau (fused threshold) but CLIP crop agreement < delta_a        (independent unsupported-crop test photographs)
  gate_veto_similarity   fused confidence >= tau, crop agreement ok, class similarity < delta_b          (unsupported / unrelated development test photographs)
All other entries are copied from ml/reports/realworld_v4/qa_images.json. Writes ml/reports/v6/qa_images_v6.json.
    python -m ml.realworld.v6.pick_qa_images_v6
"""
import json

import numpy as np
from scipy.special import softmax

from backend.services.domain_gates import V3Gates
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.evaluate_models import CLASSES, CLS_CROP
from ml.realworld.v6.posthoc import Methods, load
from ml.realworld.v6.policy_fused import CANDS, G, rejected

CFG = json.load(open(PROJECT_ROOT / "backend" / "analysis_config_v3.json", encoding="utf-8"))


def main():
    R = load("v3_train")
    M = Methods(R)
    gates = V3Gates(PROJECT_ROOT / "backend" / G["assets"], G["delta_a_crop_agreement"], G["delta_b_class_similarity"], CLS_CROP, k=G["k"])
    tau = CFG["fusion"]["tau"]
    out = json.load(open(PROJECT_ROOT / "ml" / "reports" / "realworld_v4" / "qa_images.json", encoding="utf-8"))
    found = {}
    for name, key in (("v4_unsupcrop_test", "gate_veto_crop"), ("unsup_test", "gate_veto_similarity"), ("unrel_test", "gate_veto_similarity")):
        D = load(name)
        M.prepare(D)
        P = softmax(M.score(D, **CANDS["fusion"]), axis=1)
        conf, pred = P.max(1), P.argmax(1)
        ok = ~rejected(D)
        for i in np.argsort(-conf):
            if not ok[i] or conf[i] < tau or key in found:
                continue
            a, b = gates.crop_agreement(D["clip_emb"][i], int(pred[i])), gates.class_similarity(D[CFG["fusion"]["view"] and "vit_rw_v3_feat"][i], int(pred[i]))
            if key == "gate_veto_crop" and a < G["delta_a_crop_agreement"]:
                found[key] = {"path": str(D["paths"][i]), "predicted": CLASSES[pred[i]], "confidence": float(conf[i]), "crop_agreement": float(a), "dataset": str(D["src"][i]), "rule": "fused"}
            if key == "gate_veto_similarity" and a >= G["delta_a_crop_agreement"] and 0.3 < b < G["delta_b_class_similarity"]:
                found[key] = {"path": str(D["paths"][i]), "predicted": CLASSES[pred[i]], "confidence": float(conf[i]), "class_similarity": float(b), "set": name, "rule": "fused"}
    out.update(found)
    json.dump(out, open(PROJECT_ROOT / "ml" / "reports" / "v6" / "qa_images_v6.json", "w", encoding="utf-8"), indent=1)
    print({k: {kk: vv for kk, vv in v.items() if kk != "path"} for k, v in found.items()})


if __name__ == "__main__":
    main()
