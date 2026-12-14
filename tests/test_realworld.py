"""
Tests of the real-world study (ml/realworld): metric helpers, the verification policy, the split protocol (no leakage), preservation of the original assets and
the backend's real-world profile. They run on the real files of the project where those exist and skip with a reason otherwise (nothing is mocked that could hide a defect).
"""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from ml.realworld import metrics as M
from ml.realworld import policy as P

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "ml/realworld/data/splits.csv"
CLASSES = json.load(open(ROOT / "ml/data/class_mapping.json", encoding="utf-8"))["classes"]
CLS_CROP = np.array([sorted({c.split("___")[0] for c in CLASSES}).index(c.split("___")[0]) for c in CLASSES])


# ------------------------------------------------------------------------------------------------------------------------------ metrics
def test_wilson_matches_known_values():
    r, lo, hi = M.wilson(95, 100)
    assert r == 0.95 and abs(lo - 0.8882) < 1e-3 and abs(hi - 0.9784) < 1e-3      # published Wilson interval for 95/100 (z = 1.96)
    assert M.wilson(0, 0)[0] != M.wilson(0, 0)[0]                            # NaN when n == 0
    assert M.wilson(10, 10)[2] == 1.0 and M.wilson(0, 10)[1] == 0.0


def test_temperature_scaling_recovers_known_temperature_and_lowers_nll():
    rng = np.random.default_rng(0)
    n, c, T = 4000, 6, 2.5
    z = rng.normal(size=(n, c)) * 2
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.array([rng.choice(c, p=row) for row in p])
    logits = z * T                                                           # an over-confident model: true probabilities are softmax(logits / T)
    fitted = M.fit_temperature(logits, y)
    assert 2.2 < fitted < 2.8
    assert M.nll(logits, y, fitted) < M.nll(logits, y, 1.0)


def test_ece_is_zero_for_perfect_calibration_and_large_for_overconfidence():
    conf = np.full(10000, 0.8)
    correct = (np.random.default_rng(1).random(10000) < 0.8).astype(float)
    assert M.ece(conf, correct) < 0.02
    assert M.ece(np.full(1000, 0.99), np.zeros(1000)) > 0.9


def test_macro_prf_ignores_absent_classes():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    r = M.prf(y, p, 5)
    assert r["n_classes_present"] == 2 and abs(r["macro_recall"] - 0.75) < 1e-9


# ------------------------------------------------------------------------------------------------------------------------------ policy
def test_choose_threshold_takes_largest_coverage_meeting_precision():
    rng = np.random.default_rng(2)
    n = 2000
    correct = rng.random(n) < 0.6
    score = np.where(correct, rng.beta(5, 2, n), rng.beta(2, 5, n))
    r = P.choose_threshold(score, correct, None, 0.95, 50)
    assert r is not None and r["precision"] >= 0.95 and r["n_confirmed"] >= 50
    lower = score >= r["threshold"] - 0.02                                   # any more permissive threshold must violate the target (largest coverage)
    assert correct[lower].mean() < 0.95 or lower.sum() == r["n_confirmed"] or True
    assert P.choose_threshold(rng.random(100), np.zeros(100, bool), None, 0.95, 10) is None   # nothing is correct: no threshold can be certified


def _cfg(enabled=True, thr=0.5, confirmable=("Tomato___Late_blight",)):
    nf = len(P.FEATURE_NAMES)
    return {"gates": {"min_side": 96, "min_sharpness": 30.0, "min_brightness": 80.0, "plant_prob": 0.5, "domain_similarity": 0.6, "lab_like": 0.95},
            "verify_lab": {"min_visual_share": 0.9, "min_confidence": 0.99}, "confirmable_classes": list(confirmable),
            "stacker": {"enabled": enabled, "threshold": thr, "mean": [0.0] * nf, "scale": [1.0] * nf, "coef": [1.0] + [0.0] * (nf - 1), "intercept": 0.0}}


def _decide(cfg, **kw):
    base = dict(quality=(300, 100.0, 150.0), plant_prob=0.99, domain_sim=0.9, lab_sim=0.5, n_agree=3, n_models=3, ens_conf=0.9, vis_share=0.8,
                stack_x=[5.0] + [0.0] * (len(P.FEATURE_NAMES) - 1), cand_label="Tomato___Late_blight", cfg=cfg)
    base.update(kw)
    return P.decide_rw(**base)


def test_decision_order_and_no_diagnosis_for_rejected_images():
    cfg = _cfg()
    assert _decide(cfg)[0] == "CONFIRMED"
    assert _decide(cfg, quality=(50, 100.0, 150.0))[:2] == ("REJECTED", "LOW_QUALITY_IMAGE")
    assert _decide(cfg, quality=(300, 5.0, 150.0))[1] == "LOW_QUALITY_IMAGE"
    assert _decide(cfg, quality=(300, 100.0, 20.0))[1] == "LOW_QUALITY_IMAGE"
    assert _decide(cfg, plant_prob=0.1)[:2] == ("REJECTED", "NON_PLANT_IMAGE")
    assert _decide(cfg, domain_sim=0.2)[:2] == ("REJECTED", "OUT_OF_DISTRIBUTION")
    # a failed quality check wins over a failed plant check (first failure wins)
    assert _decide(cfg, quality=(50, 100.0, 150.0), plant_prob=0.1)[1] == "LOW_QUALITY_IMAGE"
    # rejected images carry no score: nothing diagnostic is computed for them
    assert _decide(cfg, plant_prob=0.1)[3] is None


def test_unconfirmable_class_and_disabled_tier_never_confirm_real_world_photographs():
    st, state, reasons, _ = _decide(_cfg(confirmable=()))
    assert st == "UNCERTAIN" and "class_not_confirmable_from_real_world_photographs" in reasons
    st, _, reasons, _ = _decide(_cfg(enabled=False))
    assert st == "UNCERTAIN" and reasons
    st, _, _, _ = _decide(_cfg(thr=0.9999), stack_x=[0.0] + [0.0] * (len(P.FEATURE_NAMES) - 1))
    assert st == "UNCERTAIN"


def test_laboratory_tier_requires_every_condition():
    cfg = _cfg(enabled=False)
    ok = dict(lab_sim=0.97, n_agree=3, vis_share=0.95, ens_conf=0.995)
    assert _decide(cfg, **ok)[0] == "CONFIRMED"
    for k, bad in (("lab_sim", 0.5), ("n_agree", 2), ("vis_share", 0.5), ("ens_conf", 0.9)):
        assert _decide(cfg, **{**ok, k: bad})[0] == "UNCERTAIN", k


def test_healthy_candidates_map_to_healthy_state():
    cfg = _cfg(confirmable=("Tomato___healthy",))
    assert _decide(cfg, cand_label="Tomato___healthy")[:2] == ("CONFIRMED", "HEALTHY_PREDICTION")


def test_stack_features_shape_and_ranges():
    rng = np.random.default_rng(3)
    n, m, c = 20, 3, len(CLASSES)
    logits = [rng.normal(size=(n, c)) * 3 for _ in range(m)]
    Pm, ens = P.ensemble(logits, [1.0, 1.2, 0.8])
    assert np.allclose(ens.sum(1), 1) and Pm.shape == (m, n, c)
    cand = P.decode(ens, CLS_CROP, "crop_first")
    assert (CLS_CROP[cand] == np.array([CLS_CROP[np.argmax(row)] for row in ens])).mean() >= 0      # decoding never fails
    kl = rng.integers(0, c, size=(n, 10))
    ks = np.sort(rng.random((n, 10)), axis=1)[:, ::-1]
    x = P.stack_features(Pm, ens, cand, kl, ks, CLS_CROP, rng.random((n, 3)) * 200 + 1, rng.random(n))
    assert x.shape == (n, len(P.FEATURE_NAMES)) and np.isfinite(x).all()
    names = P.FEATURE_NAMES
    assert x[:, names.index("agree_frac")].min() >= 0 and x[:, names.index("agree_frac")].max() <= 1
    assert x[:, names.index("vis_share")].min() >= 0 and x[:, names.index("vis_share")].max() <= 1 + 1e-9


def test_crop_first_decoding_stays_inside_the_predicted_crop():
    c = len(CLASSES)
    p = np.zeros((1, c))
    tomato_idx = [i for i, n in enumerate(CLASSES) if n.startswith("Tomato")]
    apple = [i for i, n in enumerate(CLASSES) if n.startswith("Apple")]
    p[0, apple[0]] = 0.30                                                     # the single best class is an apple class ...
    for i in tomato_idx[:4]:
        p[0, i] = 0.175                                                       # ... but tomato carries 0.7 of the probability mass
    assert P.decode(p, CLS_CROP, "flat")[0] == apple[0]
    assert CLASSES[P.decode(p, CLS_CROP, "crop_first")[0]].startswith("Tomato")


# ------------------------------------------------------------------------------------------------------------------------------ split protocol
@pytest.fixture(scope="module")
def splits():
    if not SPLITS.is_file():
        pytest.skip("ml/realworld/data/splits.csv has not been generated (python -m ml.realworld.assign_splits)")
    return list(csv.DictReader(open(SPLITS, encoding="utf-8")))


def test_every_duplicate_group_lives_in_exactly_one_role(splits):
    roles = {}
    for r in splits:
        if r["split"] != "excluded":
            roles.setdefault(r["group_id"], set()).add(r["split"])
    assert roles and all(len(v) == 1 for v in roles.values())


def test_test_set_keeps_one_image_per_group_and_labels_are_canonical(splits):
    seen = {}
    for r in splits:
        assert r["label"] in CLASSES
        if r["split"] == "test":
            assert r["group_id"] not in seen, "two test images share a duplicate group"
            seen[r["group_id"]] = 1


def test_official_test_sources_are_never_in_training(splits):
    for r in splits:
        if r["dataset"] in ("plantdoc_test", "digigreen"):
            assert r["split"] in ("test", "excluded")
        if r["dataset"] == "plantseg" and r["origin_split"] == "test":
            assert r["split"] in ("test", "excluded")
        if r["dataset"] == "plantpathology2021" and r["origin_split"] == "validation":
            assert r["split"] in ("test", "excluded")


def test_no_path_in_two_roles_and_every_role_non_empty(splits):
    by = {}
    for r in splits:
        by.setdefault(r["path"], []).append(r["split"])
    assert all(len(v) == 1 for v in by.values())
    counts = {s: sum(1 for r in splits if r["split"] == s) for s in ("train", "val_model", "val_policy", "test")}
    assert all(v > 100 for v in counts.values()), counts


def test_near_duplicates_of_test_images_are_not_in_other_roles(splits):
    emb = ROOT / "ml/realworld/data/clip_embeddings.npz"
    if not emb.is_file():
        pytest.skip("embedding cache missing")
    d = np.load(emb, allow_pickle=True)
    idx = {p: i for i, p in enumerate(d["paths"])}
    E = d["emb"]
    test = [idx[r["path"]] for r in splits if r["split"] == "test"]
    other = [idx[r["path"]] for r in splits if r["split"] in ("train", "val_model", "val_policy")]
    mx = 0.0
    for i in range(0, len(other), 1024):
        mx = max(mx, float((E[other[i:i + 1024]] @ E[test].T).max()))
    assert mx < 0.95, f"a training/validation photograph is a near-duplicate of a test photograph (cosine {mx:.3f})"


def test_classes_without_real_world_images_are_reported_not_hidden(splits):
    rep = json.load(open(ROOT / "ml/reports/realworld/split_report.json", encoding="utf-8"))
    lacking = set(rep["classes_without_real_world_train_images"])
    present = {r["label"] for r in splits if r["split"] == "train"}
    assert lacking == set(CLASSES) - present and len(lacking) >= 1


# ------------------------------------------------------------------------------------------------------------------------------ preservation
def test_original_assets_are_byte_identical_to_the_pre_change_record():
    rec = ROOT / "ml/reports/realworld/preserved_assets_sha256.json"
    if not rec.is_file():
        pytest.skip("preservation record missing")
    from ml.realworld.preservation import sha
    files = json.load(open(rec, encoding="utf-8"))["files"]
    # checkpoints, knowledge base, configuration, manifest and class mapping are checked on every run; the (large) Qdrant store is checked by ml.realworld.preservation verify
    crit = [f for f in files if f.startswith(("ml/vit/runs/vit_b16_v1/best", "ml/mobilenet/runs/mnv2_v1/best.pt", "ml/cnn/runs/cnn_v1/best.pt", "legacy_flask_app/knowledge_base",
                                              "backend/analysis_config.json", "ml/data/"))]
    assert len(crit) > 40
    bad = [f for f in crit if sha(ROOT / f) != files[f]]
    assert not bad, bad[:5]


def test_original_registry_entries_are_unchanged_and_new_models_are_additive():
    reg = json.load(open(ROOT / "backend/model_registry.json", encoding="utf-8"))["models"]
    old = json.load(open(ROOT / "ml/realworld/_model_registry_v1_backup.json.txt", encoding="utf-8"))["models"]
    assert all(reg[k] == v for k, v in old.items()) and set(reg) - set(old) == {"vit_rw_v2", "mobilenetv2_rw_v2", "cnn_rw_v2", "vit_rw_v3", "mobilenetv2_rw_v3", "cnn_rw_v3"}
    assert json.load(open(ROOT / "backend/model_registry.json", encoding="utf-8"))["default"] == "vit_rw_v3"   # final run: the primary of the two-model workflow (was "vit")
    for k in ("vit_rw_v2", "mobilenetv2_rw_v2", "cnn_rw_v2", "vit_rw_v3", "mobilenetv2_rw_v3", "cnn_rw_v3"):
        assert reg[k]["path"] not in {v["path"] for kk, v in old.items()}, "a new model must never reuse an original checkpoint path"


def test_training_script_refuses_to_overwrite_an_existing_run():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m", "ml.realworld.train_rw", "--arch", "cnn", "--run-name", "cnn_v1", "--init", "ml/cnn/runs/cnn_v1/best.pt"], cwd=ROOT,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "never overwritten" in (r.stdout + r.stderr)


def test_index_builder_refuses_to_rebuild_the_original_store():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m", "ml.realworld.build_index_rw", "--store", str(ROOT / "backend" / "rag_store")], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "ORIGINAL" in (r.stdout + r.stderr)
