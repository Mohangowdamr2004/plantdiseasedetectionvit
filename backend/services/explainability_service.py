"""
explainability_service.py
-------------------------
Where did the model "look"? One method per architecture, all real computations on the real weights (no placeholder images):

  ViT-B/16 (and the legacy ViT reference)  attention rollout   -- the existing ml/vit/vit_explainability.py implementation
  MobileNetV2, custom CNN                  Grad-CAM            -- gradient-weighted class activation map of the last
                                                                  convolutional feature map for the PREDICTED class

SCIENTIFIC LIMITS (also shown to the user):
  * Both maps show which image regions carried the most weight for the model's decision. They are NOT confirmed infected
    pixels and NOT a lesion segmentation; the highlighted area is not an infected-area percentage and none is computed.
  * Exact lesion boundaries would need a separately trained and validated segmentation model and pixel-level annotations,
    which this project does not have.
  * Maps from different methods are not directly comparable with each other.
The old "affected region" boxes of the legacy explainability code are deliberately NOT used: a box around the strongest patch
reads as a located lesion, which attention rollout cannot establish.
"""

import base64
import contextlib
import io
import logging
import os
import tempfile

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)
MAX_SIDE = 384  # longest side of the images returned to the client (keeps responses small)
OVERLAY_ALPHA = 0.55  # matches the default of the client-side opacity slider

METHODS = {
    "attention_rollout": "Attention rollout (ViT)",
    "grad_cam": "Grad-CAM (convolutional network)",
}
LIMITS_NOTE = (
    "Highlighted regions are where this model placed the most weight when making its prediction, so they influenced the "
    "prediction. They are not confirmed infected pixels and not a lesion segmentation, and no infected-area percentage is "
    "computed. Exact lesion boundaries would need a separately trained and validated segmentation model and pixel-level "
    "annotations, which this project does not have.")
METHOD_NOTES = {
    "attention_rollout": "Method: attention rollout, available only for the ViT models (it uses the transformer's attention matrices).",
    "grad_cam": ("Method: Grad-CAM, the appropriate technique for convolutional models such as MobileNetV2 and the custom CNN; "
                 "attention rollout is available only for the ViT."),
}


@contextlib.contextmanager
def _in_scratch_dir():
    """ml/vit/vit_explainability.py creates ./static/generated at import time; import it from a scratch directory."""
    prev = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            yield
        finally:
            os.chdir(prev)


def _png_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _jpg_b64(img):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def display_size(size, max_side=MAX_SIDE):
    w, h = size
    scale = min(1.0, max_side / max(w, h))
    return max(1, round(w * scale)), max(1, round(h * scale))


def colorize(grid):
    """blue (low) -> green -> red (high), same colormap as the legacy ViT code. grid: HxW floats in [0, 1] -> HxWx3 uint8."""
    r = np.clip(1.5 - np.abs(4 * grid - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * grid - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * grid - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def render_images(image, grid, alpha=OVERLAY_ALPHA):
    """
    Returns the three images of the explanation, all at exactly the same pixel size (the resized original):
      original  RGB copy of the uploaded photo
      heatmap   RGBA colour map of the bicubic-upsampled grid; the alpha channel IS the influence value, so regions the model
                gave little weight are transparent and only the influential regions tint the photo (the client multiplies
                this layer by its opacity slider)
      overlay   original composited with the heatmap layer at global opacity `alpha`
    """
    size = display_size(image.size)
    original = image.convert("RGB").resize(size, Image.BILINEAR)
    g = np.clip(np.asarray(grid, dtype=np.float32), 0.0, 1.0)
    heat_gray = Image.fromarray((g * 255).astype(np.uint8), mode="L").resize(size, Image.BICUBIC)
    v = np.asarray(heat_gray, dtype=np.float32) / 255.0
    heat = Image.fromarray(np.dstack([colorize(v), (v * 255).astype(np.uint8)]), mode="RGBA")
    layer = heat.copy()
    layer.putalpha(Image.fromarray((v * alpha * 255).astype(np.uint8), mode="L"))
    overlay = Image.alpha_composite(original.convert("RGBA"), layer).convert("RGB")
    return original, heat, overlay


def grad_cam_grid(model, x, class_idx, layer):
    """
    Grad-CAM (Selvaraju et al., 2017): weights = global-average-pooled gradient of the class score w.r.t. the activations of
    `layer`; map = ReLU(sum_k weights_k * activation_k), min-max scaled to [0, 1]. Uses torch.autograd.grad, so no parameter
    gradients are accumulated. Returns (grid HxW float32 numpy, has_signal bool).
    """
    store = {}
    handle = layer.register_forward_hook(lambda _m, _i, out: store.__setitem__("a", out))
    try:
        with torch.enable_grad():
            logits = model(x)
            act = store["a"]
            grads = torch.autograd.grad(logits[0, class_idx], act)[0]
    finally:
        handle.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=1))[0].detach().float().cpu().numpy()
    top = float(cam.max())
    if not np.isfinite(top) or top <= 0:
        return np.zeros_like(cam, dtype=np.float32), False
    cam = cam - cam.min()
    return (cam / max(float(cam.max()), 1e-12)).astype(np.float32), True


def _grad_cam_layer(lm):
    if lm.kind == "mobilenetv2":
        return lm.model.features[-1]               # last conv block, 7x7 at 224 px
    if lm.kind == "cnn":
        return lm.model.features[-1][4]            # last ReLU before the final max-pool (8x8 at 128 px)
    raise ValueError(f"no Grad-CAM layer defined for model kind {lm.kind}")


def explain(lm, image, x, class_idx):
    """
    Explanation for the PREDICTED class of one image. `x` is the normalised input tensor already built by the prediction
    service (same preprocessing as the prediction). Never raises: on failure returns {available: False, reason}.
    """
    try:
        if lm.kind == "vit":
            with _in_scratch_dir():
                from ml.vit import vit_explainability as ve
            grid_size = lm.image_size // lm.model.config.patch_size
            _, grid, reliable = ve.generate_vit_attention(image, lm.model, lm.processor, lm.device, grid_size)
            method = "attention_rollout"
            note_extra = "" if reliable else (" Attention was nearly uniform for this photo, so the map shows no clear focus and "
                                              "no localisation is claimed.")
        elif lm.kind in ("mobilenetv2", "cnn"):
            grid, has_signal = grad_cam_grid(lm.model, x, class_idx, _grad_cam_layer(lm))
            reliable = has_signal
            method = "grad_cam"
            note_extra = "" if has_signal else " The class score had no positive gradient evidence, so no regions are highlighted."
        else:
            return {"available": False, "reason": f"No explanation method is implemented for model kind '{lm.kind}'."}
        original, heat, overlay = render_images(image, grid)
        return {
            "available": True, "method": method, "method_label": METHODS[method], "reliable": bool(reliable),
            "image_size": {"width": original.width, "height": original.height}, "grid_size": int(np.asarray(grid).shape[0]),
            "attention_grid": np.round(np.asarray(grid, dtype=np.float32), 4).tolist(),
            "original_jpeg_base64": _jpg_b64(original), "heatmap_png_base64": _png_b64(heat),
            "overlay_png_base64": _png_b64(overlay), "overlay_alpha": OVERLAY_ALPHA,
            "note": LIMITS_NOTE + note_extra, "method_note": METHOD_NOTES[method],
        }
    except Exception as exc:  # noqa: BLE001 - an explanation must never break a prediction
        logger.exception("explanation failed")
        return {"available": False, "reason": f"explanation failed: {type(exc).__name__}"}
