"""V7: the five user-facing result tiers (CONFIRMED / PROBABLE / UNCERTAIN / UNSUPPORTED / UNSUITABLE).
A tier only EXPLAINS a verdict: it must never change status / state, never create a diagnosis or treatment plan for an unconfirmed result, and the served rule must equal the
experiment that fitted it (ml/realworld/v7/tiers.py)."""
import io
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import ROOT

CFG = json.load(open(ROOT / "backend" / "analysis_config_v3.json", encoding="utf-8"))
FEATS = ROOT / "ml" / "realworld" / "features"
NEEDED = [FEATS / "v3_dev_test.npz", FEATS / "v3_dev_test__vit_rw_v3.npz", FEATS / "v3_dev_test__mobilenetv2_rw_v3.npz", ROOT / "backend/gate_assets_vit_rw_v3.npz"]
needs_features = pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="cached v3 features not present")
needs_models = pytest.mark.skipif(not all(p.exists() for p in NEEDED + [ROOT / "ml/vit/runs/vit_b16_rw_v3/best/model.safetensors", ROOT / "ml/mobilenet/runs/mnv2_rw_v3/best.pt",
                                                                      ROOT / "backend/rag_store/meta.json"]), reason="v3 checkpoints / vector store not present")
CID = {"X-Client-Id": "v7-test-client-01"}
KEYS = {"CONFIRMED", "PROBABLE", "UNCERTAIN", "UNSUPPORTED", "UNSUITABLE"}


def stub(gates=True):
    from backend.services.analysis_service import AnalysisService
    s = SimpleNamespace(cfg=CFG, fusion=CFG["fusion"], gates=gates)
    return lambda *a: AnalysisService._tier(s, *a)


def test_config_tier_block_is_the_fitted_one():
    t = CFG["tiers"]
    rep = json.load(open(ROOT / "ml/reports/v7/tiers.json", encoding="utf-8"))
    assert t["enabled"] and t["probable_min_confidence"] == rep["p_lo"] and 0.5 <= t["probable_min_confidence"] < CFG["fusion"]["tau"]
    assert rep["grid_val_policy"][str(t["probable_min_confidence"])]["accuracy"] >= 0.85     # the fitting rule of the experiment
    # the confirmation threshold is the V6 one re-fitted with the SAME rule for the crop-view score (ml/realworld/v7/policy_tta.py); never lowered by hand
    assert CFG["fusion"]["v6_tau"] == 0.9514
    pt = json.load(open(ROOT / "ml/reports/v7/policy_tta.json", encoding="utf-8"))
    assert CFG["fusion"]["tau"] == pt["crop_tta"]["tau"] and pt["adopted"] is True and all(pt["criteria"].values())


def test_tier_rules():
    tier = stub()
    tau, p = CFG["fusion"]["tau"], CFG["tiers"]["probable_min_confidence"]
    assert tier("CONFIRMED", "SUPPORTED_PREDICTION", 0.99, True, True)["key"] == "CONFIRMED"
    assert tier("REJECTED", "LOW_QUALITY_IMAGE", 0.99, False, True)["key"] == "UNSUITABLE"
    assert tier("REJECTED", "NON_PLANT_IMAGE", 0.2, False, True)["key"] == "UNSUITABLE"
    assert tier("UNCERTAIN", "UNCERTAIN_PREDICTION", (p + tau) / 2, True, True)["key"] == "PROBABLE"
    assert tier("UNCERTAIN", "UNCERTAIN_PREDICTION", (p + tau) / 2, False, True)["key"] == "UNCERTAIN"       # the models must agree
    assert tier("UNCERTAIN", "UNCERTAIN_PREDICTION", (p + tau) / 2, True, False)["key"] == "UNCERTAIN"       # and the safety gates must not object
    assert tier("UNCERTAIN", "UNCERTAIN_PREDICTION", p - 0.01, True, True)["key"] == "UNCERTAIN"             # below the probable threshold
    assert tier("UNCERTAIN", "UNCERTAIN_PREDICTION", tau + 0.01, True, False)["key"] == "UNSUPPORTED"        # vetoed although confident
    # a broken gate asset must never produce PROBABLE / UNSUPPORTED claims
    broken = stub(gates=False)
    assert broken("UNCERTAIN", "UNCERTAIN_PREDICTION", (p + tau) / 2, True, True)["key"] == "UNCERTAIN"
    assert broken("UNCERTAIN", "UNCERTAIN_PREDICTION", tau + 0.01, True, False)["key"] == "UNCERTAIN"


def test_tier_text_never_overclaims():
    tier = stub()
    for args in (("CONFIRMED", "SUPPORTED_PREDICTION", 0.99, True, True), ("UNCERTAIN", "UNCERTAIN_PREDICTION", 0.8, True, True), ("UNCERTAIN", "UNCERTAIN_PREDICTION", 0.3, False, True),
                 ("UNCERTAIN", "UNCERTAIN_PREDICTION", 0.99, True, False), ("REJECTED", "LOW_QUALITY_IMAGE", 0.9, False, True)):
        t = tier(*args)
        assert t["key"] in KEYS and t["order"] == ["CONFIRMED", "PROBABLE", "UNCERTAIN", "UNSUPPORTED", "UNSUITABLE"]
        low = (t["meaning"] + t["headline"]).lower()
        assert "guarantee" in t["note"].lower() and "100%" not in low and "certain to be" not in low
        if t["key"] != "CONFIRMED":
            assert "confirms this" not in low


@needs_features
def test_served_tier_rule_equals_the_experiment_on_cached_development_features():
    """AnalysisService._tier applied to every development photograph (statuses derived exactly as the service derives them) == ml.realworld.v7.tiers.tiers."""
    from backend.services.domain_gates import V3Gates
    from ml.realworld.evaluate_models import CLS_CROP
    from ml.realworld.v6.policy_fused import G
    from ml.realworld.v7 import tiers as TI
    from ml.realworld.v7.analyze_tta import load_served
    gates = V3Gates(ROOT / "backend" / G["assets"], G["delta_a_crop_agreement"], G["delta_b_class_similarity"], CLS_CROP, k=G["k"])
    D, z = load_served("v3_dev_test")              # the SERVED views (full + flip, plus the crop views when the config enables them)
    S = TI.decide(D, gates, z)
    p_lo = CFG["tiers"]["probable_min_confidence"]
    ref = TI.tiers(S, p_lo)
    tier = stub()
    tau = CFG["fusion"]["tau"]
    got = []
    for i in range(len(ref)):
        if S["rej"][i]:
            st, state = "REJECTED", "LOW_QUALITY_IMAGE"
        elif S["conf"][i] >= tau and S["gate_ok"][i]:
            st, state = "CONFIRMED", "SUPPORTED_PREDICTION"
        else:
            st, state = "UNCERTAIN", "UNCERTAIN_PREDICTION"
        got.append(tier(st, state, float(S["conf"][i]), bool(S["agree"][i]), bool(S["gate_ok"][i]))["key"])
    assert list(ref) == got
    # the measured shares quoted in the config are the ones this code reproduces
    md = CFG["tiers"]["measured_development"]["share"]
    for k in KEYS:
        assert abs(float(np.mean(np.array(got) == k)) - md[k]) < 5e-4


@pytest.fixture(scope="module")
def v7app(tmp_path_factory):
    from backend.app import create_app
    tmp = tmp_path_factory.mktemp("v7")
    shutil.copytree(ROOT / "backend" / "rag_store", tmp / "rag_store")
    app = create_app({"TESTING": True, "DEVICE": "cpu", "HISTORY_DB": tmp / "h.db", "FEEDBACK_DB": tmp / "f.db", "FEEDBACK_IMAGES_DIR": tmp / "fi", "RAG_STORE_DIR": tmp / "rag_store"})
    yield app.test_client()
    app.extensions["plantify"]["analysis"].close()


@needs_models
def test_analyze_endpoint_returns_a_consistent_tier(v7app):
    d = np.load(FEATS / "v3_dev_test.npz", allow_pickle=True)
    seen = set()
    for i in range(0, 2263, 113):
        path = ROOT / str(d["paths"][i]).replace("\\", "/") if not str(d["paths"][i]).startswith(("C:", "/")) else __import__("pathlib").Path(str(d["paths"][i]))
        if not path.is_file():
            continue
        r = v7app.post("/api/disease/analyze", data={"image": (io.BytesIO(path.read_bytes()), "x.jpg")}, content_type="multipart/form-data", headers=CID)
        assert r.status_code == 200
        j = r.get_json()["data"]
        t = j["tier"]
        seen.add(t["key"])
        assert t["key"] in KEYS
        if j["status"] == "CONFIRMED":
            assert t["key"] == "CONFIRMED" and "recommendations" in j
        elif j["status"] == "REJECTED":
            assert t["key"] == "UNSUITABLE"
        else:
            assert t["key"] in {"PROBABLE", "UNCERTAIN", "UNSUPPORTED"}
            assert "recommendations" not in j                                  # an unconfirmed result never gets a treatment plan
            assert all(e["aspect"] in ("symptoms", "causes", "monitoring", "consult_expert") for e in j["evidence"]["passages"])
        if t["key"] == "PROBABLE":
            assert j["fusion"]["fused_confidence"] >= CFG["tiers"]["probable_min_confidence"] and not j["fusion"]["models_disagree"]
    assert len(seen) >= 2
