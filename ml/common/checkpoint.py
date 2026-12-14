"""
checkpoint.py
-------------
One loading path for the two plain-PyTorch classifiers (MobileNetV2, custom CNN).
(The ViT keeps its Hugging Face directory format -- see ml/vit/vit_model.py.)

Checkpoint file (.pt) layout:
    {"arch": "mobilenetv2" | "cnn",
     "state_dict": ...,
     "classes": [36 class names in index order],
     "image_size": int, "mean": [3], "std": [3],
     "meta": {...free-form provenance: weights source, epochs, val metrics...}}
"""

from pathlib import Path

import torch

from ml.cnn.cnn_model import CNN_IMAGE_SIZE, CNN_MEAN, CNN_STD, build_cnn
from ml.mobilenet.mobilenet_model import (IMAGENET_MEAN, IMAGENET_STD, MOBILENET_IMAGE_SIZE,
                                          build_mobilenetv2)

ARCH_DEFAULTS = {
    "mobilenetv2": {"image_size": MOBILENET_IMAGE_SIZE, "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
    "cnn": {"image_size": CNN_IMAGE_SIZE, "mean": list(CNN_MEAN), "std": list(CNN_STD)},
}


def build_arch(arch, num_classes, pretrained=True, allow_random_init=False):
    """Returns (model, weights_source)."""
    if arch == "mobilenetv2":
        return build_mobilenetv2(num_classes, pretrained=pretrained, allow_random_init=allow_random_init)
    if arch == "cnn":
        return build_cnn(num_classes), "random initialisation -- trained from scratch"
    raise ValueError(f"unknown arch {arch!r}")


def save_checkpoint(path, model, arch, classes, meta=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = ARCH_DEFAULTS[arch]
    tmp = path.with_suffix(".tmp")
    torch.save({"arch": arch, "state_dict": model.state_dict(), "classes": list(classes),
                "image_size": d["image_size"], "mean": d["mean"], "std": d["std"], "meta": meta or {}}, tmp)
    tmp.replace(path)  # atomic: a crash mid-save can never leave a truncated best.pt


def safe_torch_load(path):
    """torch.load with weights_only=True (no arbitrary pickle code execution). The checkpoints written by this
    project also store `torch.__version__` (a TorchVersion object) in their metadata, so that one type is allow-listed."""
    from torch.torch_version import TorchVersion
    with torch.serialization.safe_globals([TorchVersion]):
        return torch.load(path, map_location="cpu", weights_only=True)


def load_checkpoint(path, device="cpu"):
    """Returns (model.eval() on device, info dict with classes/image_size/mean/std/meta/arch)."""
    ck = safe_torch_load(path)
    model, _ = build_arch(ck["arch"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    info = {k: ck[k] for k in ("arch", "classes", "image_size", "mean", "std", "meta")}
    return model, info
