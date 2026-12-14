"""V7: the SERVED crop-view fusion (backend/analysis_config_v3.json -> fusion.crop_views) must equal the experiment that adopted it (ml/realworld/v7/tta_views.py + analyze_tta.py): the same
three views, mirror image averaged per view, logits averaged over the views, the same calibrated fusion. Real checkpoints, real CLIP, real knowledge base (like tests/test_v6_fusion.py)."""
import io
import json
import shutil

import numpy as np
import pytest

from ml.realworld.v7.analyze_tta import fused, logits
from tests.conftest import ROOT

CFG = json.load(open(ROOT / "backend" / "analysis_config_v3.json", encoding="utf-8"))
FEATS = ROOT / "ml" / "realworld" / "features"
NEEDED = [FEATS / "v3_dev_test.npz", FEATS / "v3_dev_test__vit_rw_v3.npz", FEATS / "v3_dev_test__mobilenetv2_rw_v3.npz", ROOT / "ml/reports/v7/tta/v3_dev_test__crop85.npz",
          ROOT / "ml/reports/v7/tta/v3_dev_test__crop70.npz", ROOT / "ml/vit/runs/vit_b16_rw_v3/best/model.safetensors", ROOT / "ml/mobilenet/runs/mnv2_rw_v3/best.pt", ROOT / "backend/rag_store/meta.json"]
needs = pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="v3 checkpoints / cached features not present")
CID = {"X-Client-Id": "v7-crop-view-client-01"}


def test_configuration_enables_exactly_the_adopted_views():
    fu = CFG["fusion"]
    assert fu["crop_views"] == [0.85, 0.7] and fu["view"] == "tta_flip" and fu["weights"] == {"vit_rw_v3": 0.7, "mobilenetv2_rw_v3": 0.3}
    res = json.load(open(ROOT / "ml/reports/v7/tta_results.json", encoding="utf-8"))
    assert res["adopted"] and res["chosen_on_val_policy"] == "+ crop85 + crop70"
    md = fu["measured_development"]
    assert md["accuracy_fusion"] > md["accuracy_fusion_v6_views"] + 0.015 and md["paired_bootstrap_95ci_of_difference_vs_v6_fusion"][0] > 0     # the declared accuracy rule
    assert md["false_confirmed_unsupported_crop_test"] <= md["v6_for_comparison_same_subset_refit"]["false_confirmed_unsupported_crop_test"]


@pytest.fixture(scope="module")
def app_client(tmp_path_factory):
    from backend.app import create_app
    tmp = tmp_path_factory.mktemp("v7cv")
    shutil.copytree(ROOT / "backend" / "rag_store", tmp / "rag_store")
    app = create_app({"TESTING": True, "DEVICE": "cpu", "HISTORY_DB": tmp / "h.db", "FEEDBACK_DB": tmp / "f.db", "FEEDBACK_IMAGES_DIR": tmp / "fi", "RAG_STORE_DIR": tmp / "rag_store"})
    yield app, app.test_client()
    app.extensions["plantify"]["analysis"].close()


@needs
def test_served_crop_view_fusion_equals_the_offline_experiment_on_real_photographs(app_client):
    from ml.realworld.v6.posthoc import load
    D = load("v3_dev_test")
    P = fused(logits(D, "v3_dev_test", ["crop85", "crop70"]))
    classes = app_client[0].extensions["plantify"]["analysis"].classes
    checked, same_label, max_diff = 0, 0, 0.0
    for i in range(7, 2263, 160):
        path = __import__("pathlib").Path(str(D["paths"][i]))
        if not path.is_file():
            continue
        out = app_client[1].post("/api/disease/analyze", data={"image": (io.BytesIO(path.read_bytes()), "x.jpg")}, content_type="multipart/form-data", headers=CID).get_json()["data"]
        if out.get("candidate") is None:        # rejected by the quality / plant gate: no model ran
            continue
        checked += 1
        same_label += out["candidate"]["raw_label"] == classes[int(P[i].argmax())]
        max_diff = max(max_diff, abs(out["candidate"]["calibrated_confidence"] - float(P[i].max())))
        assert out["fusion"]["enabled"] and out["candidate"]["model"] == "fusion"
    assert checked >= 8, checked
    assert same_label == checked and max_diff < 0.02, (same_label, checked, max_diff)      # CPU vs cached GPU logits: numerical noise only
