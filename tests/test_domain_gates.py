"""Unsupported-image gates of the v3 profile (backend/services/domain_gates.py). Real cached features and real packaged assets; no model is run here."""
import json

import numpy as np
import pytest

from tests.conftest import ROOT

ASSETS = ROOT / "backend" / "gate_assets_vit_rw_v3.npz"
FEAT = ROOT / "ml" / "realworld" / "features"
needs = pytest.mark.skipif(not (ASSETS.is_file() and (FEAT / "v3_val_policy__vit_rw_v3.npz").is_file() and (FEAT / "v3_val_policy.npz").is_file()), reason="gate assets / cached features missing")


def _gates(da=0.0063, db=0.7804):
    from backend.services.domain_gates import V3Gates
    from ml.realworld.evaluate_models import CLS_CROP
    return V3Gates(ASSETS, da, db, CLS_CROP)


@needs
def test_backend_gate_arithmetic_equals_the_offline_fitted_gate_on_real_features():
    from ml.realworld.v3 import evaluate_v3 as E
    from ml.realworld.v4.fit_gates import Scores
    g = _gates()
    sc = Scores("vit_rw_v3")
    pol = json.load(open(ROOT / "ml/reports/realworld_v3/policy_vit_v3.json"))
    d = E.load("v3_val_policy", pol["models"], pol["view"])
    _, _, pred, _ = E.states(d, pol["temperatures"], pol["tau"])
    meta = np.load(FEAT / "v3_val_policy.npz", allow_pickle=True)
    ft = np.load(FEAT / "v3_val_policy__vit_rw_v3.npz")["feat"]
    idx = np.arange(0, len(pred), 11)[:100]
    a_off, _ = sc.crop_prob(meta["clip_emb"][idx], pred[idx])
    b_off = sc.class_sim(ft[idx], pred[idx])
    a_on = np.array([g.crop_agreement(meta["clip_emb"][i], pred[i]) for i in idx])
    b_on = np.array([g.class_similarity(ft[i], pred[i]) for i in idx])
    assert np.abs(a_on - a_off).max() < 1e-3 and np.abs(b_on - b_off).max() < 5e-3      # float16 reference embeddings: tiny rounding only


@needs
def test_gate_thresholds_in_the_config_are_the_fitted_ones_and_the_asset_hash_matches():
    import hashlib
    cfg = json.load(open(ROOT / "backend" / "analysis_config_v3.json", encoding="utf-8"))["v3_policy"]
    gp = json.load(open(ROOT / "ml/reports/realworld_v4/gate_policy_vit_v3.json"))
    g = cfg["gates"]
    assert g["delta_a_crop_agreement"] == gp["delta_a_crop_agreement"] and g["delta_b_class_similarity"] == gp["delta_b_class_similarity"] and g["assets_sha256"] == hashlib.sha256(ASSETS.read_bytes()).hexdigest()
    assert cfg["tau"] == gp["tau_unchanged"]                    # the confidence threshold was not lowered (or changed) to make room for the gates


@needs
def test_a_gate_can_only_veto_never_confirm():
    ft = np.load(FEAT / "v3_val_policy__vit_rw_v3.npz")["feat"][0]
    emb = np.load(FEAT / "v3_val_policy.npz", allow_pickle=True)["clip_emb"][0]
    ok, vals, why = _gates(-1.0, -1.0).check(emb, ft, 3)
    assert ok and why == []
    ok, vals, why = _gates(2.0, 2.0).check(emb, ft, 3)
    assert not ok and set(why) == {"crop_not_supported_by_clip", "unlike_training_images_of_predicted_class"} and 0 <= vals["crop_agreement"] <= 1
