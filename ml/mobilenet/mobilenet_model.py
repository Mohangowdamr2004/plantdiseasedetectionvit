"""
mobilenet_model.py
------------------
MobileNetV2 (torchvision) fine-tuned for the 36 PlantVillage classes.

Weights: torchvision's ImageNet-1k pretrained MobileNetV2 (`IMAGENET1K_V2`) are the
starting point when available -- this is TRANSFER LEARNING / FINE-TUNING, not
training from scratch. The ImageNet classifier is replaced by a fresh
Dropout -> Linear(1280, num_classes) head.

If the pretrained weights cannot be downloaded (offline), `build_mobilenetv2`
raises unless `allow_random_init=True`, in which case the run is recorded as
"from scratch" by the caller. We never silently fall back.
"""

import torch.nn as nn
from torchvision import models

MOBILENET_IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_mobilenetv2(num_classes=36, pretrained=True, allow_random_init=False):
    """Returns (model, weights_source) where weights_source is a human-readable string."""
    if pretrained:
        try:
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
            source = "torchvision MobileNet_V2_Weights.IMAGENET1K_V2 (ImageNet-1k pretrained; fine-tuned)"
        except Exception as exc:  # noqa: BLE001 - network/cache failure
            if not allow_random_init:
                raise RuntimeError(f"could not load pretrained MobileNetV2 weights: {exc}") from exc
            model = models.mobilenet_v2(weights=None)
            source = "random initialisation (pretrained weights unavailable) -- trained from scratch"
    else:
        model = models.mobilenet_v2(weights=None)
        source = "random initialisation -- trained from scratch"
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
    return model, source
