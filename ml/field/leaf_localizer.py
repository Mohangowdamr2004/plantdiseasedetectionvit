"""
leaf_localizer.py
-----------------
Classical computer-vision leaf localisation for cluttered, real-world photographs (OpenCV + NumPy, local, no learned weights, no API).

The three classifiers were trained on single leaves on plain backgrounds. For a field photograph the localizer tries to find the dominant
leaf region so the classifier can be shown a PlantVillage-like view (leaf cropped, optionally on a neutral background).

  1. colour segmentation in HSV: "plant-coloured" pixels (green through yellow-green, with some saturation), plus brown/yellow pixels that are
     ENCLOSED by plant-coloured ones (lesions inside the leaf) via morphological closing and hole filling;
  2. the largest connected components (>= MIN_AREA of the image) form the leaf mask; GrabCut (initialised from the mask) refines the boundary;
  3. the bounding box (+ margin, made square) is the crop; `masked` additionally replaces the background by neutral grey.

It is a HEURISTIC: it can fail (no plant-coloured pixels, several leaves, green background, autumn/dry leaves). It reports `found=False` instead of
guessing, and whether it actually improves accuracy on real photographs is MEASURED in ml/field/evaluate_field.py before it is used.
"""

import cv2
import numpy as np
from PIL import Image

WORK_SIDE = 512
MIN_AREA = 0.04        # a leaf region must cover at least 4 % of the image
FULL_FRAME = 0.80      # if the leaf bbox already covers >= 80 % of the image (a PlantVillage-style close-up) the image is left unchanged
MARGIN = 0.08


def _plant_mask(hsv):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= 25) & (h <= 95) & (s >= 35) & (v >= 40)               # yellow-green .. green .. blue-green
    return green.astype(np.uint8)


def localize(img, grabcut=True):
    """
    img: PIL RGB. Returns dict(found, bbox (x0, y0, x1, y1) in ORIGINAL pixels, leaf_fraction, crop (PIL), masked (PIL), full_frame, mask_fraction).
    """
    w0, h0 = img.size
    scale = min(1.0, WORK_SIDE / max(w0, h0))
    small = img.resize((max(1, round(w0 * scale)), max(1, round(h0 * scale))), Image.BILINEAR) if scale < 1 else img
    rgb = np.asarray(small.convert("RGB"))
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = _plant_mask(hsv)
    k = max(3, int(0.02 * max(h, w)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))   # joins fragments, bridges lesions
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA * h * w]
    if not keep:
        return {"found": False, "bbox": (0, 0, w0, h0), "leaf_fraction": 0.0, "crop": img, "masked": img, "full_frame": False, "mask_fraction": float(mask.mean())}
    keep.sort(key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    leaf = np.isin(lab, keep[:2]).astype(np.uint8)                       # the two largest regions (a leaf can be split by a vein/shadow)
    # fill holes (lesions, light patches) inside the region
    ff = leaf.copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 2)
    leaf = np.where(ff == 2, leaf, 1).astype(np.uint8)
    if grabcut and 0.03 * h * w < leaf.sum() < 0.97 * h * w:
        gc = np.where(leaf > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        er = cv2.erode(leaf, np.ones((k, k), np.uint8))
        gc[er > 0] = cv2.GC_FGD
        try:
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
            refined = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
            if refined.sum() >= 0.5 * leaf.sum():
                leaf = refined
        except cv2.error:
            pass
    ys, xs = np.where(leaf > 0)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = x1 - x0, y1 - y0
    m = int(MARGIN * max(bw, bh))
    side = max(bw, bh) + 2 * m
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, x1 = int(round(cx - side / 2)), int(round(cx + side / 2))
    y0, y1 = int(round(cy - side / 2)), int(round(cy + side / 2))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    bbox = tuple(int(round(v / scale)) for v in (x0, y0, x1, y1))
    bbox = (bbox[0], bbox[1], min(w0, bbox[2]), min(h0, bbox[3]))
    frac = float(leaf.mean())
    full = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) >= FULL_FRAME * w0 * h0
    if full:
        return {"found": True, "bbox": (0, 0, w0, h0), "leaf_fraction": frac, "crop": img, "masked": img, "full_frame": True, "mask_fraction": float(mask.mean())}
    crop = img.crop(bbox)
    # neutral-background version: mask resized to the original resolution
    big = cv2.resize(leaf, (w0, h0), interpolation=cv2.INTER_NEAREST)
    arr = np.asarray(img.convert("RGB")).copy()
    arr[big == 0] = (128, 128, 128)
    masked = Image.fromarray(arr).crop(bbox)
    return {"found": True, "bbox": bbox, "leaf_fraction": frac, "crop": crop, "masked": masked, "full_frame": False, "mask_fraction": float(mask.mean())}
