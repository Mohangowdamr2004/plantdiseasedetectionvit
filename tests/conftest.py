"""
Shared pytest fixtures.

IMPORTANT: the model fixtures below are RANDOM-WEIGHT stand-ins (a tiny ViT, an untrained CNN and
an untrained MobileNetV2). They exist only to test API plumbing, preprocessing, shapes, error
handling and model selection. They say NOTHING about the accuracy of the real trained models,
which is measured exclusively by ml/evaluation/evaluate_model.py.
"""

import io
import json
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The suite must not depend on a developer's local backend/.env (a copy of .env.example sets PLANTIFY_ENV=production with an EMPTY secret key, which makes the real
# application refuse to start). Real environment variables beat the .env file, so pin the development defaults BEFORE backend.config is first imported.
for _k, _v in (("PLANTIFY_ENV", "development"), ("PLANTIFY_COOKIE_SECURE", "0"), ("PLANTIFY_REQUIRE_AUTH", "0")):
    os.environ.setdefault(_k, _v)
os.environ["PLANTIFY_ENV"] = "development"
os.environ["PLANTIFY_REQUIRE_AUTH"] = "0"
os.environ["PLANTIFY_CORS_ORIGINS"] = "http://localhost:5173,http://127.0.0.1:5173"
os.environ["PLANTIFY_COOKIE_SECURE"] = "0"

CLASS_MAPPING = ROOT / "ml" / "data" / "class_mapping.json"


def make_image_bytes(size=(256, 256), color=(40, 140, 60), fmt="JPEG"):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    buf.seek(0)
    return buf


@pytest.fixture(scope="session")
def classes():
    return json.load(open(CLASS_MAPPING, encoding="utf-8"))["classes"]


@pytest.fixture(scope="session")
def fixture_models(tmp_path_factory, classes):
    """Writes random-weight checkpoints for vit / cnn / mobilenetv2 and a registry JSON that points to them
    (plus one model whose checkpoint deliberately does not exist)."""
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

    from ml.common.checkpoint import build_arch, save_checkpoint

    d = tmp_path_factory.mktemp("fixture_models")
    # tiny ViT in the same on-disk format as ml/vit/vit_model.save_vit()
    cfg = ViTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                    image_size=224, patch_size=16, num_labels=len(classes),
                    id2label=dict(enumerate(classes)), label2id={c: i for i, c in enumerate(classes)})
    vit = ViTForImageClassification(cfg)
    vit_dir = d / "vit"
    vit.save_pretrained(vit_dir, safe_serialization=True)
    ViTImageProcessor(size={"height": 224, "width": 224}, image_mean=[0.5] * 3, image_std=[0.5] * 3).save_pretrained(vit_dir)
    json.dump({"classes": classes}, open(vit_dir / "class_mapping.json", "w"))

    cnn, _ = build_arch("cnn", len(classes))
    save_checkpoint(d / "cnn.pt", cnn, "cnn", classes, meta={"note": "random weights (test fixture)"})
    mnv2, _ = build_arch("mobilenetv2", len(classes), pretrained=False)
    save_checkpoint(d / "mnv2.pt", mnv2, "mobilenetv2", classes, meta={"note": "random weights (test fixture)"})

    registry = {"default": "vit", "models": {
        "vit": {"label": "ViT-B/16", "kind": "vit", "role": "primary", "path": str(vit_dir), "description": "fixture"},
        "mobilenetv2": {"label": "MobileNetV2", "kind": "mobilenetv2", "role": "comparison", "path": str(d / "mnv2.pt"), "description": "fixture"},
        "cnn": {"label": "Custom CNN", "kind": "cnn", "role": "comparison", "path": str(d / "cnn.pt"), "description": "fixture"},
        "ghost": {"label": "Not trained", "kind": "cnn", "role": "comparison", "path": str(d / "does_not_exist.pt"), "description": "fixture"},
    }}
    reg_file = d / "registry.json"
    json.dump(registry, open(reg_file, "w"))
    return reg_file


@pytest.fixture()
def app(tmp_path, fixture_models):
    from backend.app import create_app
    return create_app({
        "TESTING": True, "DEVICE": "cpu", "MODEL_REGISTRY_FILE": fixture_models,
        # registry paths in the fixture are absolute; project-root join keeps absolute paths unchanged
        "HISTORY_DB": tmp_path / "history.db", "MAX_UPLOAD_MB": 1,
        "PERFORMANCE_REPORT_FILE": tmp_path / "no_report.json",
        "FEEDBACK_DB": tmp_path / "feedback.db", "FEEDBACK_IMAGES_DIR": tmp_path / "feedback_images",
    })


@pytest.fixture()
def client(app):
    return app.test_client()
