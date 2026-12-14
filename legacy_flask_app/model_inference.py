"""
model_inference.py
-------------------
Loads the Vision Transformer (ViT) checkpoint once at import time, and
exposes predict(image) which turns a validated leaf photo into a
disease label + confidence score -- the PREDICTION PIPELINE, protected
as "do not alter" (model weights, preprocessing, confidence
calculation).

The attention heatmap and affected-region crop shown on the results
page are a SEPARATE, non-invasive pipeline living in
vit_explainability.py: predict() calls it AFTER the label/confidence
are already computed, using the same forward pass's attention output.
Nothing in that module can change what gets predicted here -- see
vit_explainability.py's module docstring for the full explanation of
that boundary.

WHY NOT `transformers.pipeline()`:
The earlier version of this project used
`pipeline("image-classification", model=...)`, which is convenient but
hides the raw forward pass — it never returns attention weights. To
draw a heatmap we need the image processor and the model as separate
objects, so we load them directly instead.

MODEL CHECKPOINT
-----------------
MODEL_NAME points at the team's own fine-tuned checkpoint (see
train_plant_classifier.py), not the public hub checkpoint the project
started with. It was produced by freezing the original public
checkpoint's ViT backbone and training a fresh linear classifier head
restricted to exactly the 36 disease classes present in MP_dataset/
(the team's own dataset, covering 14 crops) -- the public checkpoint's
44 classes included 6 unrelated tea-leaf categories with no crop name
at all. A backup of the original public checkpoint is kept at
models/existing_model_backup/ (see train_plant_classifier.py's model
assembly step) in case this one ever needs to be rolled back.
"""

import logging
import os
import uuid

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

import vit_explainability

logger = logging.getLogger(__name__)

MODEL_NAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "trained_model")

logger.info(f"Loading ViT checkpoint '{MODEL_NAME}'...")
_processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
# attn_implementation="eager" is required here: transformers silently
# upgrades ViT to the "sdpa" attention backend on torch>=2.1.1, and
# sdpa does NOT populate attention weights -- output_attentions=True
# is honored but every entry in outputs.attentions comes back as None.
# Attention rollout needs real per-layer attention tensors, so we pin
# the backend that actually computes them.
_model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME, output_attentions=True, attn_implementation="eager"
)
_model.eval()

# ASSUMPTION: single accelerator, no batching — fine for a capstone
# demo doing one image at a time. If the demo machine has a GPU, this
# picks it up automatically; no code change needed either way.
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model.to(_device)
logger.info(f"Model + image processor loaded on device: {_device}")


def _infer_grid_size() -> int:
    """
    Work out the ViT's patch grid size (e.g. 14 for a 224px image with
    16px patches) from the loaded model/processor's own config, rather
    than hardcoding it — so this keeps working if MODEL_NAME above is
    swapped for a checkpoint with a different input or patch size.
    """
    try:
        image_size = getattr(_processor, "crop_size", None) or _processor.size
        image_size = image_size.get("height") or image_size.get("shortest_edge")
        patch_size = _model.config.patch_size
        return image_size // patch_size
    except Exception:
        # ASSUMPTION: fall back to the common ViT-Base default
        # (224 / 16 = 14) if the config shape is ever unexpected.
        logger.warning("Could not infer patch grid size from config; defaulting to 14x14.")
        return 14


_GRID_SIZE = _infer_grid_size()


def predict(image: Image.Image, unique_id: str = None) -> dict:
    """
    Run the ViT model on a validated PIL image. This is THE prediction
    pipeline -- label and confidence below come straight from the
    model's own softmax output and are never touched by anything in
    vit_explainability.py.

    `unique_id` (e.g. a per-request uuid4().hex from detection.py) is
    used only to name the heatmap/affected-region files saved to
    static/generated/ -- it plays no role in prediction. If omitted, a
    fresh one is generated so predict() can still be called standalone
    (e.g. in tests) without a caller having to think about filenames.

    Returns:
        {
            "label": "<raw model label, e.g. Apple___Apple_scab>",
            "confidence": 91.42,          # float percentage, 0-100
            "heatmap_base64": "<PNG bytes as base64 text>",
            "heatmap_path": "static/generated/attention_heatmap_<id>.jpg" or None,
            "affected_regions": [ {region_base64, bbox, confidence, image_path}, ... ] or None,
        }
    """
    if unique_id is None:
        unique_id = uuid.uuid4().hex

    inputs = _processor(images=image, return_tensors="pt")
    inputs = {k: v.to(_device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = _model(**inputs, output_attentions=True)

    probs = torch.softmax(outputs.logits, dim=-1)[0]
    top_idx = int(torch.argmax(probs).item())
    label = _model.config.id2label[top_idx]
    confidence = float(probs[top_idx].item()) * 100

    # ------------------------------------------------------------------
    # Explainability pipeline: runs AFTER label/confidence are already
    # final, reads the SAME forward pass's attention output, and cannot
    # feed anything back into the classifier. See vit_explainability.py.
    # A failure here (heatmap or region generation) must never break the
    # prediction response -- caught broadly and logged, falling back to
    # "no visualization available" rather than a 500.
    # ------------------------------------------------------------------
    heatmap_b64 = None
    heatmap_path = None
    affected_regions = None
    try:
        raw_attention, grid, reliable = vit_explainability.generate_vit_attention(
            image, _model, _processor, _device, _GRID_SIZE
        )

        try:
            heatmap_image = vit_explainability.create_attention_heatmap(grid, image, reliable)
            heatmap_b64 = vit_explainability._pil_to_base64(heatmap_image, fmt="PNG")
            heatmap_path = vit_explainability.save_attention_visualization(heatmap_image, unique_id)
        except Exception as e:
            logger.error(f"Attention heatmap generation failed for {unique_id}: {e}")

        try:
            regions = vit_explainability.extract_affected_region(image, grid, reliable)
            if regions:
                affected_regions = []
                for i, region in enumerate(regions):
                    region_path = vit_explainability.save_affected_region(region["image"], unique_id, index=i)
                    affected_regions.append({
                        "region_base64": vit_explainability._pil_to_base64(region["image"], fmt="PNG"),
                        "bbox": region["bbox"],
                        "confidence": region["confidence"],
                        "image_path": region_path,
                    })
        except Exception as e:
            logger.error(f"Affected-region extraction failed for {unique_id}: {e}")
    except Exception as e:
        # generate_vit_attention() itself failed (e.g. an unexpected
        # attentions shape) -- prediction above already succeeded, so
        # still return it, just with no visualization at all.
        logger.error(f"ViT explainability pipeline failed for {unique_id}: {e}")

    return {
        "label": label,
        "confidence": confidence,
        "heatmap_base64": heatmap_b64,
        "heatmap_path": heatmap_path,
        "affected_regions": affected_regions,
    }
