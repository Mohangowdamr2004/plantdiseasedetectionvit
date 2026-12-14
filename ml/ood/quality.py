"""
quality.py
----------
Basic image-quality measurements. These detect *technically poor* images (too small, blurred). They do NOT establish that an image
contains a plant or a supported crop -- a sharp photograph of a building passes every check here. Plant presence and domain are
handled by plant_presence.py and the classifier-based OOD score.

  min_side   shorter image side in pixels (as uploaded)
  sharpness  95th percentile of the BLOCK-WISE variance of the Laplacian: the grayscale image is resized to 256 x 256 (bilinear), the
             central 224 x 224 Laplacian is cut into 7 x 7 blocks of 32 px and the 95th percentile of the block variances is taken.
             Large = some regions contain fine detail (sharp), small = no region does (blurred). Using the best blocks instead of the whole image
             means a sharp leaf on a plain background (large uniform areas) is not mistaken for a blurred photograph. Still a content-dependent
             heuristic, not a measurement of focus.

Thresholds are NOT hand-picked: they are derived in ml/ood/quality_study.py from controlled degradation experiments (see
docs/TESTING_REPORT.md) and stored in backend/validation_artifacts/validation_config.json.
"""

import numpy as np
from PIL import Image

_LAPLACIAN_SIDE = 256
_BLOCK = 32
_BLOCKS = 7
_PERCENTILE = 95


def min_side(img):
    return int(min(img.size))


def sharpness(img):
    g = np.asarray(img.convert("L").resize((_LAPLACIAN_SIDE, _LAPLACIAN_SIDE), Image.BILINEAR), dtype=np.float64)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]          # 254 x 254
    n = _BLOCK * _BLOCKS                                                                       # 224
    o = (lap.shape[0] - n) // 2
    blocks = lap[o:o + n, o:o + n].reshape(_BLOCKS, _BLOCK, _BLOCKS, _BLOCK).var(axis=(1, 3))
    return float(np.percentile(blocks, _PERCENTILE))


def brightness(img):
    """Mean grey level 0-255 of the image (a very low value = under-exposed / dark photograph)."""
    return float(np.asarray(img.convert("L"), dtype=np.float64).mean())


def quality_failures(img, thresholds):
    """thresholds: {"min_side": int, "min_sharpness": float}. Returns a list of failed check codes (empty = acceptable)."""
    failures = []
    if min_side(img) < thresholds["min_side"]:
        failures.append("low_resolution")
    if sharpness(img) < thresholds["min_sharpness"]:
        failures.append("blurry")
    if thresholds.get("min_brightness") is not None and brightness(img) < thresholds["min_brightness"]:
        failures.append("too_dark")
    return failures
