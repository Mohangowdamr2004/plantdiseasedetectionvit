"""
quality_v6.py -- additional, cheap image-quality measurements (V6). Pure NumPy/PIL/SciPy, no model.

  overexposed_fraction  share of pixels with luminance >= 245 (glare / blown-out highlights)
  dark_fraction         share of pixels with luminance <= 25
  contrast              standard deviation of the luminance
  foreground_fraction   share of pixels that differ clearly from the colour of the image border ring (a proxy for "how much of the frame is the subject"; a plain background
                        gives the leaf area, a cluttered scene gives a high value that is NOT leaf area)
  background_clutter    mean per-channel standard deviation of the border ring (a plain background is low, a cluttered one high)
  n_subjects            number of large connected foreground regions (>= 4 % of the frame) -- a HINT that several separate leaves / objects are in view, not a count of leaves

These are heuristics. Which of them is actually informative about classification errors is MEASURED in ml/realworld/v6/quality_validation.py; the advisory messages that use them
only quote measured effects (backend/validation_artifacts/quality_advisory_v6.json) and never block an image.
"""
import numpy as np
from PIL import Image
from scipy import ndimage

SIDE = 96


def _small(img, side=SIDE):
    return np.asarray(img.convert("RGB").resize((side, side), Image.BILINEAR), dtype=np.float32)


def measure(img):
    rgb = _small(img)
    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    ring = np.concatenate([rgb[:8].reshape(-1, 3), rgb[-8:].reshape(-1, 3), rgb[8:-8, :8].reshape(-1, 3), rgb[8:-8, -8:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    dist = np.sqrt(((rgb - bg) ** 2).sum(-1))
    fg = dist > 45.0
    fg_open = ndimage.binary_opening(fg, iterations=1)
    lab, n = ndimage.label(fg_open)
    sizes = ndimage.sum(fg_open, lab, range(1, n + 1)) if n else np.array([])
    return {"overexposed_fraction": float((lum >= 245).mean()), "dark_fraction": float((lum <= 25).mean()), "contrast": float(lum.std()),
            "foreground_fraction": float(fg.mean()), "background_clutter": float(ring.std(axis=0).mean()),
            "n_subjects": int((sizes >= 0.04 * SIDE * SIDE).sum())}
