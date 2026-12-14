"""V6: the served fusion (backend/analysis_config_v3.json -> "fusion") must equal the experiment that validated it (ml/realworld/v6/policy_fused.py) -- same weights, temperatures,
flip-averaged view and threshold -- and must not change the safety behaviour. Real checkpoints, real CLIP, real knowledge base."""
import io
import json
import shutil

import numpy as np
import pytest
from scipy.special import log_softmax, softmax

from tests.conftest import ROOT

CFG = json.load(open(ROOT / "backend" / "analysis_config_v3.json", encoding="utf-8"))
FEATS = ROOT / "ml" / "realworld" / "features"
NEEDED = [FEATS / "v3_dev_test.npz", FEATS / "v3_dev_test__vit_rw_v3.npz", FEATS / "v3_dev_test__mobilenetv2_rw_v3.npz", ROOT / "ml/vit/runs/vit_b16_rw_v3/best/model.safetensors",
          ROOT / "ml/mobilenet/runs/mnv2_rw_v3/best.pt", ROOT / "backend/rag_store/meta.json"]
needs = pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="v3 checkpoints / cached features not present")
CID = {"X-Client-Id": "v6-test-client-01"}


@pytest.fixture(scope="module")
def v6(tmp_path_factory):
    from backend.app import create_app
    tmp = tmp_path_factory.mktemp("v6")
    shutil.copytree(ROOT / "backend" / "rag_store", tmp / "rag_store")
    app = create_app({"TESTING": True, "DEVICE": "cpu", "HISTORY_DB": tmp / "h.db", "FEEDBACK_DB": tmp / "f.db", "FEEDBACK_IMAGES_DIR": tmp / "fi", "RAG_STORE_DIR": tmp / "rag_store"})
    yield app, app.test_client()
    app.extensions["plantify"]["analysis"].close()


def offline(i, d, f):
    """the fusion exactly as the experiment defines it: the cached full + flip view, plus (V7) the cached centre-crop views when the configuration enables them"""
    w, T = CFG["fusion"]["weights"], CFG["temperatures"]
    views = [np.load(ROOT / "ml/reports/v7/tta" / f"v3_dev_test__crop{int(round(fr * 100))}.npz") for fr in (CFG["fusion"].get("crop_views") or [])]
    s = 0
    for k, wk in w.items():
        z = (f[k]["logits"][i] + f[k]["logits_flip"][i]) / 2
        if views:
            z = np.mean([z] + [(v[k][i] + v[k + "_flip"][i]) / 2 for v in views], axis=0)
        s = s + wk * log_softmax(z / T[k])
    p = softmax(s)
    return int(p.argmax()), float(p.max())


def test_fusion_block_is_the_validated_one():
    fu = CFG["fusion"]
    assert fu["enabled"] and set(fu["weights"]) == {"vit_rw_v3", "mobilenetv2_rw_v3"} and abs(sum(fu["weights"].values()) - 1.0) < 1e-9 and fu["view"] == "tta_flip"
    rep = json.load(open(ROOT / "ml/reports/v6/policy_fused.json", encoding="utf-8"))["fusion"]
    assert rep["dev_test"]["accuracy"] > 0.7645                                  # the fusion was adopted only because it improved the development set
    if fu.get("crop_views"):                                                      # V7: tau was re-fitted with the same rule for the crop-view score and all four declared criteria were met
        pt = json.load(open(ROOT / "ml/reports/v7/policy_tta.json", encoding="utf-8"))
        assert fu["tau"] == pt["crop_tta"]["tau"] and pt["adopted"] and fu["v6_tau"] == rep["tau"] and fu["crop_views"] == [0.85, 0.7]
    else:
        assert fu["tau"] == rep["tau"]
    post = json.load(open(ROOT / "ml/reports/v6/posthoc.json", encoding="utf-8"))["experiments"]["H3_vit_mnv2_fusion"]
    assert post["fitted_on_val_policy"]["a"] == fu["weights"]["vit_rw_v3"] and post["adopt"] is True


@needs
def test_served_fusion_matches_the_offline_experiment_on_real_photographs(v6):
    d = np.load(FEATS / "v3_dev_test.npz", allow_pickle=True)
    f = {k: dict(np.load(FEATS / f"v3_dev_test__{k}.npz")) for k in CFG["fusion"]["weights"]}
    classes = v6[0].extensions["plantify"]["analysis"].classes
    checked, label_equal, max_diff = 0, 0, 0.0
    for i in range(0, 2263, 150):
        path = ROOT / str(d["paths"][i]).replace("\\", "/") if not str(d["paths"][i]).startswith(("C:", "/")) else __import__("pathlib").Path(str(d["paths"][i]))
        if not path.is_file():
            continue
        r = v6[1].post("/api/disease/analyze", data={"image": (io.BytesIO(path.read_bytes()), "x.jpg")}, content_type="multipart/form-data", headers=CID)
        assert r.status_code == 200, r.get_json()
        out = r.get_json()["data"]
        if out.get("candidate") is None:        # rejected by the quality / plant gate: no model ran
            continue
        lab, conf = offline(i, d, f)
        checked += 1
        label_equal += out["candidate"]["raw_label"] == classes[lab]
        max_diff = max(max_diff, abs(out["candidate"]["calibrated_confidence"] - conf))
        assert out["fusion"]["enabled"] and out["candidate"]["model"] == "fusion"
    assert checked >= 8, checked
    assert label_equal == checked and max_diff < 0.02, (label_equal, checked, max_diff)    # CPU vs the cached GPU logits: numerical noise only


@needs
def test_each_model_still_reports_its_own_prediction_and_agreement(v6):
    d = np.load(FEATS / "v3_dev_test.npz", allow_pickle=True)
    for i in range(0, 2263, 40):
        path = __import__("pathlib").Path(str(d["paths"][i])) if str(d["paths"][i]).startswith(("C:", "/")) else ROOT / str(d["paths"][i])
        if not path.is_file():
            continue
        out = v6[1].post("/api/disease/analyze", data={"image": (io.BytesIO(path.read_bytes()), "x.jpg")}, content_type="multipart/form-data", headers=CID).get_json()["data"]
        if out.get("candidate") is None:
            continue
        assert [m["key"] for m in out["models"]] == ["vit_rw_v3", "mobilenetv2_rw_v3"]
        assert all("own_confidence_rule" in m and "agrees_with_decision" in m for m in out["models"])
        assert out["fusion"]["models_disagree"] == (out["models"][0]["predicted_label"] != out["models"][1]["predicted_label"])
        if out["status"] == "CONFIRMED":
            assert out["candidate"]["calibrated_confidence"] >= out["fusion"]["threshold"]
        return
    pytest.skip("no accepted photograph found")
