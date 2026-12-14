"""
embedding.py
------------
Penultimate-layer embeddings + logits of the image classifiers, obtained in ONE forward pass.

The "embedding" of a model is the tensor that enters its final classification layer:
    ViT-B/16 (HF ViTForImageClassification)   768-d  layer-normalised [CLS] token         (input of `classifier`, a Linear)
    MobileNetV2 (torchvision)                 1280-d  global-average-pooled feature map     (input of `classifier`)
    custom CNN                                256-d  global-average-pooled feature map     (input of `classifier`)
A forward pre-hook on `model.classifier` captures it for all three, so the logits (and therefore the prediction) are unchanged.
"""

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


class FeatureTap:
    """Context manager: after `with FeatureTap(model) as tap: logits = ...`, `tap.feat` is the (N, D) input of model.classifier."""

    def __init__(self, model):
        self.model, self.feat, self._h = model, None, None

    def _hook(self, _module, inputs):
        self.feat = inputs[0].detach().flatten(1)

    def __enter__(self):
        self._h = self.model.classifier.register_forward_pre_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self._h.remove()
        return False


def make_transform(image_size, mean, std):
    """Identical to the evaluation / API preprocessing (bilinear resize to a square, ToTensor, Normalize)."""
    return T.Compose([T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize(mean, std)])


class _Paths(Dataset):
    def __init__(self, paths, tf, transform_image=None):
        self.paths, self.tf, self.pre = list(paths), tf, transform_image

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        if self.pre is not None:
            img = self.pre(img)
        return self.tf(img)


@torch.no_grad()
def extract(logits_fn, model, paths, tf, device, batch_size=32, workers=4, pre=None):
    """Returns (features float32 [N, D], logits float32 [N, C]) for the images at `paths`, in order."""
    loader = DataLoader(_Paths(paths, tf, pre), batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == "cuda")
    feats, logits = [], []
    with FeatureTap(model) as tap:
        for x in loader:
            out = logits_fn(x.to(device, non_blocking=True)).float()
            logits.append(out.cpu().numpy())
            feats.append(tap.feat.float().cpu().numpy())
    return np.concatenate(feats).astype(np.float32), np.concatenate(logits).astype(np.float32)


# ---- picklable image degradations (DataLoader workers on Windows cannot pickle lambdas) ----
class Downscale:
    """Resize to side x side (Lanczos); the normal pipeline then up-samples it, as it would for any small upload."""

    def __init__(self, side):
        self.side = int(side)

    def __call__(self, img):
        return img.resize((self.side, self.side), Image.LANCZOS)


class Blur:
    def __init__(self, sigma):
        self.sigma = float(sigma)

    def __call__(self, img):
        from PIL import ImageFilter
        return img.filter(ImageFilter.GaussianBlur(self.sigma))


class Identity:
    def __call__(self, img):
        return img


class Darken:
    """Multiply pixel intensities by `factor` (< 1): a simple under-exposure simulation."""

    def __init__(self, factor):
        self.factor = float(factor)

    def __call__(self, img):
        from PIL import ImageEnhance
        return ImageEnhance.Brightness(img).enhance(self.factor)
