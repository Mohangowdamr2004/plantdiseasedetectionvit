"""
write_gate_assets.py -- packages what the serving code needs for the two unsupported-image gates fitted by ml/realworld/v4/fit_gates.py (ViT v3 profile):
  backend/gate_assets_vit_rw_v3.npz   L2-normalised penultimate embeddings of the v3 TRAINING images (float16) + their class index; CLIP crop-name text embeddings (+ group, scale)
  backend/analysis_config_v3.json     v3_policy.gates = {delta_a, delta_b, k, assets, provenance}  (backup: analysis_config_v3.pre_gates.json, written once)
The thresholds are the ones in ml/reports/realworld_v4/gate_policy_vit_v3.json (fitted on development data, evaluated on the independent unsupported-crop test set).
    python -m ml.realworld.v4.write_gate_assets --tag vit_v3     # (also: --tag mnv2_v3) -> backend/gate_assets_<model>.npz and the gates entry of backend/validation_artifacts/validation_config.json
"""
import argparse
import hashlib
import json
import shutil

import numpy as np

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.v4.sets_v4 import get_set

B = PROJECT_ROOT / "backend"


TAGS = {"vit_v3": ("vit_rw_v3", "vit_rw_v3"), "mnv2_v3": ("mobilenetv2_rw_v3", "mobilenetv2_rw_v3")}     # tag -> (model id of the features, registry key / validation-config key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="vit_v3", choices=list(TAGS))
    a = ap.parse_args()
    mid, key = TAGS[a.tag]
    gp = json.load(open(PROJECT_ROOT / f"ml/reports/realworld_v4/gate_policy_{a.tag}.json"))
    f = np.load(PROJECT_ROOT / f"ml/realworld/features/v3_train__{mid}.npz")["feat"].astype(np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    y = np.array(get_set("v3_train")["labels"], dtype=np.int16)
    assert len(f) == len(y)
    t = np.load(PROJECT_ROOT / "ml/realworld/v4/clip_crop_text.npz")
    out = B / f"gate_assets_{mid}.npz"
    np.savez_compressed(out, train_feat=f.astype(np.float16), train_y=y, names=t["names"], group=t["group"], text=t["emb"], crops=t["crops"], scale=t["scale"])
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    entry = {"delta_a_crop_agreement": gp["delta_a_crop_agreement"], "delta_b_class_similarity": gp["delta_b_class_similarity"], "k": 5, "assets": out.name, "assets_sha256": sha,
             "provenance": f"ml/realworld/v4/fit_gates.py --tag {a.tag} (fit on development data only, retention requirement 0.85); evaluation: docs/ACCURACY_REPORT.md section 'Unsupported-image safety'",
             "effect": "a CONFIRMED / accepted verdict is downgraded to UNCERTAIN when CLIP does not agree with the predicted crop or the image is unlike the training images of the predicted class; never the other way round"}
    if a.tag == "vit_v3":       # analysis endpoint (primary model of the v3 profile)
        cfgp = B / "analysis_config_v3.json"
        bak = B / "analysis_config_v3.pre_gates.json"
        if not bak.exists():
            shutil.copy(cfgp, bak)
        cfg = json.load(open(cfgp, encoding="utf-8"))
        cfg["v3_policy"]["gates"] = entry
        json.dump(cfg, open(cfgp, "w", encoding="utf-8"), indent=1)
    vp = B / "validation_artifacts" / "validation_config.json"          # single-model endpoint
    vbak = B / "validation_artifacts" / "validation_config.pre_gates.json"
    if not vbak.exists():
        shutil.copy(vp, vbak)
    vc = json.load(open(vp, encoding="utf-8"))
    vc["models"][key]["gates"] = entry
    json.dump(vc, open(vp, "w", encoding="utf-8"), indent=1)
    print(out.name, round(out.stat().st_size / 1e6, 1), "MB", sha[:16], "| gates", entry["delta_a_crop_agreement"], entry["delta_b_class_similarity"], "->", key)


if __name__ == "__main__":
    main()
