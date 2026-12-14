"""
vit_model.py
------------
Vision Transformer (ViT-B/16) for plant-disease classification -- the
project's primary model. Pure PyTorch + Hugging Face Transformers.

Checkpoint format (NOT .h5): a Hugging Face directory
    config.json, model.safetensors, preprocessor_config.json,
    class_mapping.json, vit_meta.json
loadable with `load_vit()` below (or transformers' from_pretrained directly).

Why attn_implementation differs between training and inference:
  * training  -> "sdpa": fused attention, much lower memory (matters on a 4 GB GPU)
  * explain   -> "eager": the only backend that returns per-layer attention
                 weights, which attention rollout (vit_explainability.py) needs.
Both backends use the same weights and compute the same function.
"""

import json
import os
from pathlib import Path

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

DEFAULT_BASE = "google/vit-base-patch16-224"  # ImageNet-21k pre-trained, ImageNet-1k fine-tuned


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_vit(class_names, base_checkpoint=DEFAULT_BASE, attn_implementation="sdpa"):
    """
    Loads pretrained ViT weights and replaces the classification head with a fresh
    `len(class_names)`-way head (transfer learning). Returns (model, processor).
    """
    id2label = {i: c for i, c in enumerate(class_names)}
    label2id = {c: i for i, c in id2label.items()}
    processor = AutoImageProcessor.from_pretrained(base_checkpoint)
    model = AutoModelForImageClassification.from_pretrained(
        base_checkpoint,
        num_labels=len(class_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,  # old head (e.g. 1000 ImageNet classes) is discarded
        attn_implementation=attn_implementation,
    )
    return model, processor


def save_vit(model, processor, out_dir, class_names, meta=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    processor.save_pretrained(out_dir)
    json.dump({"classes": list(class_names), "class_to_index": {c: i for i, c in enumerate(class_names)}},
              open(out_dir / "class_mapping.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump(meta or {}, open(out_dir / "vit_meta.json", "w", encoding="utf-8"), indent=2)
    return out_dir


def load_vit(checkpoint_dir, device=None, eager_attention=True):
    """
    Loads a checkpoint written by save_vit(). `eager_attention=True` (default) is
    what the explainability pipeline requires; pass False for fastest pure inference.
    Returns (model.eval() on device, processor, class_names).
    """
    device = device or pick_device()
    checkpoint_dir = str(checkpoint_dir)
    processor = AutoImageProcessor.from_pretrained(checkpoint_dir)
    model = AutoModelForImageClassification.from_pretrained(
        checkpoint_dir, attn_implementation="eager" if eager_attention else "sdpa")
    model.to(device).eval()
    mapping_file = os.path.join(checkpoint_dir, "class_mapping.json")
    if os.path.isfile(mapping_file):
        class_names = json.load(open(mapping_file, encoding="utf-8"))["classes"]
    else:
        class_names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return model, processor, class_names


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def dir_size_mb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 2**20
