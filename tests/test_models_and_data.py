"""Model plumbing, class mapping, preprocessing and dataset-manifest consistency tests."""

import csv
import io
import json

import pytest
import torch
from PIL import Image

from backend.config import Config
from backend.utils.image_utils import ImageValidationError, load_validated_image
from ml.common.checkpoint import build_arch, load_checkpoint, save_checkpoint
from ml.common.labels import parse_label
from ml.common.plantvillage_data import DEFAULT_DATASET, DEFAULT_MANIFEST, load_split
from tests.conftest import ROOT, make_image_bytes


# ---------------- class mapping / dataset ----------------
def test_class_mapping_is_consistent(classes):
    cm = json.load(open(ROOT / "ml" / "data" / "class_mapping.json", encoding="utf-8"))
    assert len(classes) == 36 and len(set(classes)) == 36
    assert cm["class_to_index"] == {c: i for i, c in enumerate(classes)}
    assert classes == sorted(p.name for p in DEFAULT_DATASET.iterdir() if p.is_dir())


def test_manifest_matches_split_policy(classes):
    rows = list(csv.DictReader(open(DEFAULT_MANIFEST, encoding="utf-8")))
    assert {r["label"] for r in rows} == set(classes)
    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    total = sum(counts.values())
    assert total == len(rows) == 64199
    for s, target in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        assert abs(counts[s] / total - target) < 0.01
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], set()).add(r["split"])
    assert all(len(v) == 1 for v in groups.values()), "a leakage group appears in more than one split"


def test_test_split_is_protected_from_training_code():
    with pytest.raises(PermissionError):
        load_split("test")
    assert len(load_split("test", allow_test=True)[0]) > 9000


def test_parse_label():
    assert parse_label("Pepper,_bell___Bacterial_spot")["plant"] == "Pepper bell"
    assert parse_label("Tomato___healthy")["is_healthy"] is True
    assert parse_label("Tomato___Late_blight")["disease"] == "Late blight"


# ---------------- model construction / checkpoints ----------------
@pytest.mark.parametrize("arch,size", [("cnn", 128), ("mobilenetv2", 224)])
def test_output_shape_is_36_classes(arch, size):
    model, _ = build_arch(arch, 36, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, size, size))
    assert out.shape == (2, 36)


def test_checkpoint_roundtrip_preserves_weights_and_metadata(tmp_path, classes):
    model, _ = build_arch("cnn", 36)
    model.eval()
    save_checkpoint(tmp_path / "m.pt", model, "cnn", classes, meta={"k": "v"})
    loaded, info = load_checkpoint(tmp_path / "m.pt")
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-6)
    assert info["classes"] == classes and info["image_size"] == 128 and info["meta"] == {"k": "v"}


def test_vit_fixture_loads_with_class_mapping(fixture_models, classes):
    from ml.vit.vit_model import load_vit
    spec = json.load(open(fixture_models))["models"]["vit"]
    model, processor, loaded_classes = load_vit(spec["path"], device="cpu", eager_attention=True)
    assert loaded_classes == classes and model.config.num_labels == 36 and processor.size["height"] == 224


def test_registry_rejects_shifted_class_order(tmp_path, classes, fixture_models):
    from backend.services.model_registry import ModelRegistry
    model, _ = build_arch("cnn", 36)
    shifted = classes[1:] + classes[:1]
    save_checkpoint(tmp_path / "bad.pt", model, "cnn", shifted)
    reg = json.load(open(fixture_models))
    reg["models"]["cnn"]["path"] = str(tmp_path / "bad.pt")
    f = tmp_path / "reg.json"
    json.dump(reg, open(f, "w"))
    registry = ModelRegistry({**{k: getattr(Config, k) for k in dir(Config) if k.isupper()},
                              "MODEL_REGISTRY_FILE": f, "DEVICE": "cpu"})
    with pytest.raises(ValueError, match="class order"):
        registry.get("cnn")
    assert registry.describe("cnn")["available"] is False


# ---------------- image preprocessing ----------------
class _FS:
    def __init__(self, data, name="a.jpg"):
        self.filename, self._d = name, data

    def read(self):
        return self._d


def _cfg():
    return {k: getattr(Config, k) for k in dir(Config) if k.isupper()}


def test_validator_returns_rgb_for_png_with_alpha():
    buf = io.BytesIO()
    Image.new("RGBA", (128, 128), (10, 200, 10, 128)).save(buf, "PNG")
    img = load_validated_image(_FS(buf.getvalue(), "leaf.png"), _cfg())
    assert img.mode == "RGB" and img.size == (128, 128)


@pytest.mark.parametrize("data,name,code", [
    (None, "", "missing_image"), (b"", "a.jpg", "empty_file"), (b"garbage", "a.jpg", "invalid_image"),
    (make_image_bytes((16, 16)).getvalue(), "a.jpg", "image_too_small"), (b"x", "a.exe", "unsupported_extension"),
])
def test_validator_errors(data, name, code):
    fs = None if data is None else _FS(data, name)
    with pytest.raises(ImageValidationError) as e:
        load_validated_image(fs, _cfg())
    assert e.value.code == code


def test_extension_spoofing_is_caught():
    """A GIF renamed .jpg is rejected by format, not trusted by extension."""
    buf = io.BytesIO()
    Image.new("P", (128, 128)).save(buf, "GIF")
    with pytest.raises(ImageValidationError) as e:
        load_validated_image(_FS(buf.getvalue(), "leaf.jpg"), _cfg())
    assert e.value.code == "unsupported_format"
