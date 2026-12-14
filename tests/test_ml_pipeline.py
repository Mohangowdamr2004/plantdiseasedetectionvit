"""End-to-end checks of the ML scripts on tiny inputs (CPU only; random-weight fixtures; no result is meaningful)."""

import json
import os
import shutil
import subprocess
import sys
import uuid

import pytest

from tests.conftest import ROOT

CPU_ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": str(ROOT)}


def test_trainer_smoke_cpu_writes_checkpoint_history_and_never_uses_test_split(tmp_path):
    name = f"pytest_smoke_{uuid.uuid4().hex[:8]}"
    run_dir = ROOT / "ml" / "cnn" / "runs" / name
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "ml.common.train_classifier", "--arch", "cnn", "--run-name", name, "--epochs", "1",
             "--batch-size", "16", "--workers", "0", "--max-train-samples", "64", "--max-val-samples", "32"],
            cwd=ROOT, env=CPU_ENV, capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, proc.stderr[-2000:]
        summary = json.load(open(run_dir / "training_summary.json"))
        assert summary["test_split_used"] is False and summary["epochs_completed"] == 1
        assert summary["device"] == "cpu" and summary["mixed_precision_fp16"] is False
        assert (run_dir / "best.pt").is_file() and (run_dir / "history.json").is_file()
        from ml.common.checkpoint import load_checkpoint
        _, info = load_checkpoint(run_dir / "best.pt")
        assert len(info["classes"]) == 36 and info["arch"] == "cnn" and info["meta"]["selected_on"].startswith("validation")
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def test_evaluator_on_partial_data_is_flagged_partial(tmp_path, fixture_models):
    import ml.evaluation.evaluate_model as ev
    reg = json.load(open(fixture_models))["models"]["cnn"]["path"]
    ev.REPORT_DIR = tmp_path / "eval"
    old = sys.argv
    sys.argv = ["evaluate_model", "--model", "cnn", "--checkpoint", reg, "--name", "t_cnn", "--limit", "24",
                "--device", "cpu", "--workers", "0", "--batch-size", "8"]
    try:
        ev.main()
    finally:
        sys.argv = old
    m = json.load(open(tmp_path / "eval" / "t_cnn" / "metrics.json"))
    assert m["partial"] is True and m["n_test_images"] == 24
    assert len(m["confusion_matrix"]) == 36 and len(m["per_class"]) == 36
    assert 0.0 <= m["accuracy"] <= 1.0 and set(m["latency_ms"]) == {"cpu_batch1"}  # no GPU touched on --device cpu
    assert (tmp_path / "eval" / "t_cnn" / "confusion_matrix.png").is_file()
    assert len(m["checkpoint_sha256"]) == 64


def test_evaluator_refuses_checkpoint_with_shifted_classes(tmp_path, classes):
    import ml.evaluation.evaluate_model as ev
    from ml.common.checkpoint import build_arch, save_checkpoint
    model, _ = build_arch("cnn", 36)
    save_checkpoint(tmp_path / "bad.pt", model, "cnn", classes[1:] + classes[:1])
    ev.REPORT_DIR = tmp_path / "eval"
    old = sys.argv
    sys.argv = ["evaluate_model", "--model", "cnn", "--checkpoint", str(tmp_path / "bad.pt"), "--name", "bad",
                "--limit", "8", "--device", "cpu", "--workers", "0"]
    try:
        with pytest.raises(SystemExit) as e:
            ev.main()
    finally:
        sys.argv = old
    assert "class order differs" in str(e.value)


def test_compare_models_excludes_partial_and_missing(tmp_path, monkeypatch):
    import ml.evaluation.compare_models as cm
    eval_dir = tmp_path / "eval"

    def write(name, partial, acc=0.9):
        d = eval_dir / name
        d.mkdir(parents=True)
        json.dump({"name": name, "partial": partial, "n_test_images": 100, "accuracy": acc,
                   "macro": {"precision": acc, "recall": acc, "f1": acc}, "weighted": {"precision": acc, "recall": acc, "f1": acc},
                   "parameters": 10, "model_size_mb": 1.0, "latency_ms": {"cpu_batch1": {"mean_ms": 5.0}},
                   "checkpoint": "x", "checkpoint_sha256": "0" * 64, "provenance": "p", "training": None}, open(d / "metrics.json", "w"))

    write("good_vit", False)
    write("partial_cnn", True)
    monkeypatch.setattr(cm, "EVAL_DIR", eval_dir)
    monkeypatch.setattr(cm, "OUT_JSON", tmp_path / "comparison.json")
    monkeypatch.setattr(sys, "argv", ["compare", "--vit", "good_vit", "--cnn", "partial_cnn", "--mobilenetv2", "never_trained"])
    cm.main()
    doc = json.load(open(tmp_path / "comparison.json"))
    assert [r["key"] for r in doc["models"]] == ["vit"]
    reasons = {u["key"]: u["reason"] for u in doc["unavailable"]}
    assert "partial smoke test" in reasons["cnn"] and "no evaluation found" in reasons["mobilenetv2"]


# ---------------- RNN (GRU) chatbot component ----------------
def test_synthetic_corpus_has_no_template_leakage_and_declares_its_provenance():
    corpus = ROOT / "ml" / "chatbot" / "data"
    if not (corpus / "intent_corpus.jsonl").is_file():
        pytest.skip("corpus not built")
    rows = [json.loads(l) for l in open(corpus / "intent_corpus.jsonl", encoding="utf-8")]
    seen = {}
    for r in rows:
        seen.setdefault(r["template"], set()).add(r["split"])
    assert all(len(v) == 1 for v in seen.values()), "a phrasing template appears in more than one split"
    meta = json.load(open(corpus / "corpus_meta.json"))
    assert "SYNTHETIC" in meta["provenance"] and "NOT KCC" in meta["provenance"]


def test_entity_masker_hides_crop_and_disease_names():
    from backend.config import Config
    from ml.chatbot.text import EntityMasker, build_lexicon
    m = EntityMasker(build_lexicon(Config.KNOWLEDGE_BASE_DIR))
    out = m.mask("How do I treat late blight on maize?")
    assert "xdisease" in out and "xcrop" in out and "blight" not in out and "maize" not in out


def test_gru_checkpoint_roundtrip_and_prediction_shape():
    from backend.config import Config
    from ml.chatbot.intent_model import INTENTS, IntentModel
    if not Config.INTENT_MODEL_FILE.is_file():
        pytest.skip("GRU checkpoint not trained yet")
    im = IntentModel.load(Config.INTENT_MODEL_FILE)
    intent, conf = im.predict("what is the capital of france")
    assert intent in INTENTS and 0.0 < conf <= 1.0
    assert "SYNTHETIC" in im.meta["data"]
