"""
vit_explainability.py
----------------------
Model-attention-based explainability for the ViT disease classifier: a
heatmap overlay and cropped "affected region" image(s), both derived
from the SAME ViT forward pass model_inference.predict() already runs
for the prediction itself -- there is no second inference here, and
nothing computed in this module is ever fed back into the classifier.

WHY THIS IS ITS OWN MODULE, SEPARATE FROM model_inference.py:
model_inference.py owns loading the model and turning a photo into
(label, confidence) -- that is the part explicitly protected as
"the prediction pipeline; do not alter." Everything in this file only
consumes attention weights AFTER a prediction has already happened.
This module could be deleted entirely and predict() would still return
correct labels and confidence scores -- that's the boundary this split
is meant to enforce structurally, not just by convention.

PIPELINE (see the ASCII diagram in the PR/spec this was built against):

    original image
        |
        +--> [model_inference.predict()] --> label + confidence   (UNCHANGED)
        |
        +--> [this module]                --> heatmap + affected region(s)

generate_vit_attention() re-derives the same per-patch attention rollout
model_inference.py used to compute inline; create_attention_heatmap()
and extract_affected_region() consume that output. Nothing here can
change what the model predicted.
"""

import base64
import io
import logging
import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

logger = logging.getLogger(__name__)

# Where save_attention_visualization()/save_affected_region() write
# files. Created at import time so a fresh checkout doesn't 500 on the
# first request just because the folder doesn't exist yet.
GENERATED_DIR = os.path.join("static", "generated")
os.makedirs(GENERATED_DIR, exist_ok=True)

# ASSUMPTION: the top 25% most-attended patches are treated as "the
# affected region." There's no ground-truth lesion mask to calibrate
# this against, so 25% is a reasonable middle ground -- tight enough to
# actually localize something instead of highlighting half the leaf,
# loose enough not to shrink to a single patch. Tune once real
# evaluation photos are available. Shared by the heatmap overlay and
# extract_affected_region() so both agree on what counts as "attended."
HIGHLIGHT_PERCENTILE = 25

# ASSUMPTION: a connected cluster of attended patches must cover at
# least this fraction of the grid to count as a genuine, reportable
# affected region -- otherwise a single stray patch that happened to
# clear the percentile cutoff (attention-map noise) would get reported
# as "a second affected region." On a 14x14 grid this is ~4 patches.
MIN_REGION_GRID_FRACTION = 0.02

# ASSUMPTION: cap how many separate region cards the results page ever
# shows, even if several small clusters clear the significance bar --
# past a handful it stops reading as "the affected regions" and starts
# being visual noise. Most leaf photos should yield 1.
MAX_REGIONS = 3

# ASSUMPTION: minimum coefficient of variation (std/mean) of the RAW,
# pre-normalization per-patch attention required before ANY region is
# reported. Min-max normalization always stretches whatever variance
# exists to fill 0-1, so thresholding the normalized grid alone can
# never tell "a genuine, spatially distinct hot spot" apart from
# "attention that's actually almost uniform across the photo" (e.g. a
# flat/textureless image, where the ViT's output is driven mostly by
# positional encoding rather than real content) -- only the RAW
# distribution's spread reveals that difference. Measured empirically
# against the checkpoint this project uses: a uniform-color test image
# and random noise both land around CV 0.11-0.13, while photos with an
# actual localized patch land around CV 0.26-0.31 -- 0.18 sits cleanly
# between them. Re-measure if the model checkpoint is ever swapped.
MIN_ATTENTION_COEFFICIENT_OF_VARIATION = 0.18


def generate_vit_attention(image: Image.Image, model, processor, device, grid_size: int):
    """
    Run the ViT forward pass with output_attentions=True and reduce it
    to a single per-patch attention map via Attention Rollout (Abnar &
    Zuidema, 2020): the per-layer attention matrices are combined,
    accounting for each layer's residual connection, into one matrix
    describing how much the final classification (the [CLS] token)
    ultimately attended to each image patch.

    This is a SECOND look at the SAME forward pass model_inference.py
    already ran for prediction -- `model`/`processor`/`device` are the
    same objects predict() uses, so no extra model load and no
    influence on the label/confidence already computed.

    Returns (raw_attention_1d, normalized_grid, reliable):
      - raw_attention_1d: 1D numpy array, length num_patches, UN-
        normalized. Kept around because min-max normalization would
        hide whether there was any real spatial signal to begin with.
      - normalized_grid: raw_attention_1d reshaped to
        (grid_size, grid_size) and min-max normalized to 0-1.
      - reliable: bool, whether the raw attention has enough spread to
        trust a specific localization claim at all (see
        MIN_ATTENTION_COEFFICIENT_OF_VARIATION) -- both
        create_attention_heatmap() and extract_affected_region() need
        this SAME verdict, or the results page can end up showing a
        confident-looking heatmap box right next to "could not be
        localized reliably."
    """
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    raw_attention_1d = _attention_rollout(outputs.attentions)
    normalized_grid = _normalize_grid(raw_attention_1d, grid_size)
    reliable = _attention_is_reliable(raw_attention_1d)
    return raw_attention_1d, normalized_grid, reliable


def _attention_rollout(attentions) -> np.ndarray:
    """
    Combine per-layer attention maps into a single "how much does the
    CLS token ultimately attend to each patch" map.

    `attentions` is a tuple with one tensor per transformer layer, each
    shaped (batch=1, num_heads, seq_len, seq_len), where
    seq_len = 1 CLS token + num_patches.

    Returns a 1D numpy array of length num_patches.
    """
    # Average over attention heads -> one (seq_len, seq_len) matrix per layer.
    layer_maps = [a.mean(dim=1).squeeze(0) for a in attentions]

    seq_len = layer_maps[0].shape[-1]
    # Rollout has to add the identity matrix at each layer to account
    # for the residual/skip connection wrapped around every attention
    # block -- without it, rollout would ignore that a token also
    # "passes itself through" at each layer.
    identity = torch.eye(seq_len, device=layer_maps[0].device, dtype=layer_maps[0].dtype)  # same device as the attention maps (GPU-safe)

    rollout = identity
    for layer_map in layer_maps:
        layer_map = layer_map + identity
        layer_map = layer_map / layer_map.sum(dim=-1, keepdim=True)
        rollout = layer_map @ rollout

    # Row 0 of the final rolled-out matrix = CLS token's attention to
    # every token; index 0 of that row is CLS-to-itself, so we drop it
    # and keep only the num_patches scores that follow.
    cls_attention = rollout[0, 1:]
    return cls_attention.detach().cpu().numpy()


def _normalize_grid(attention_map_1d: np.ndarray, grid_size: int) -> np.ndarray:
    """Reshape flat per-patch attention into grid_size x grid_size and normalize to 0-1."""
    grid = attention_map_1d.reshape(grid_size, grid_size)
    grid = grid - grid.min()
    if grid.max() > 0:
        grid = grid / grid.max()
    return grid


def _attention_is_reliable(raw_attention_map_1d: np.ndarray) -> bool:
    """
    True if the RAW (pre-normalization) per-patch attention has enough
    spatial spread to trust a specific region claim -- see
    MIN_ATTENTION_COEFFICIENT_OF_VARIATION above for why this has to
    run on the raw values rather than the normalized grid.
    """
    mean = float(raw_attention_map_1d.mean())
    if mean <= 0:
        return False
    coefficient_of_variation = float(raw_attention_map_1d.std()) / mean
    return coefficient_of_variation >= MIN_ATTENTION_COEFFICIENT_OF_VARIATION


def _connected_components(grid_mask: np.ndarray) -> list:
    """
    4-connected-component labeling over the small grid_size x grid_size
    boolean mask (<= a few hundred cells, so a plain BFS is instant --
    no need for scipy/opencv). Returns one list of (row, col) cells per
    component, in no particular order; callers filter/sort/rank as
    needed.

    WHY THIS MATTERS FOR ACCURACY: thresholding alone often flags a
    handful of isolated, scattered patches too (attention-map noise) in
    addition to the coherent hot region(s). Grouping into components
    lets callers keep only clusters big enough to mean something,
    instead of a bounding box ballooning out to wherever a single stray
    patch happens to sit.

    Shared by create_attention_heatmap() (uses only the single
    strongest component, for one overlay box) and
    extract_affected_region() (can return several, one per genuinely-
    separate hot spot).
    """
    rows, cols = grid_mask.shape
    visited = np.zeros_like(grid_mask, dtype=bool)
    components = []

    for r in range(rows):
        for c in range(cols):
            if not grid_mask[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            component = []
            while stack:
                cr, cc = stack.pop()
                component.append((cr, cc))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and grid_mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        stack.append((nr, nc))
            components.append(component)

    return components


def _colorize(normalized: np.ndarray) -> np.ndarray:
    """
    Hand-rolled blue -> green -> red colormap (low attention = blue,
    high attention = red), so we don't need to pull in matplotlib or
    opencv just for one colormap. `normalized` is a HxW float array in
    [0, 1]; returns an HxWx3 uint8 RGB array.
    """
    r = np.clip(1.5 - np.abs(4 * normalized - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * normalized - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * normalized - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def create_attention_heatmap(attention_map: np.ndarray, original_image: Image.Image, reliable: bool = True) -> Image.Image:
    """
    Build the attention heatmap overlay: upsample the low-res
    `attention_map` (the normalized grid from generate_vit_attention())
    to the original photo's resolution, then highlight -- not just tint
    -- the region the model actually attended to.

    `reliable` (from generate_vit_attention()) gates whether a specific
    box gets drawn at all. Earlier this function drew a confident
    yellow box around "the strongest patch, whatever it is" even when
    attention was essentially uniform across the photo (no real signal
    to localize), while extract_affected_region() correctly refused --
    so the results page showed a precise-looking box in a meaningless
    spot right next to "could not be localized reliably." Now both
    agree: unreliable attention gets a faint, unrestricted, box-free
    wash (an honest "no clear focus"), never a box implying an answer
    that isn't there.

    NOTE ON ACCURACY: attention rollout shows where the model looked
    when making its prediction, which correlates with diseased tissue
    but isn't a certified pixel-level lesion segmentation (there's no
    ground-truth mask to score it against) -- it's the best available
    localization signal from the classifier itself, without training a
    separate segmentation model.

    Returns a PIL.Image (RGB) -- callers base64-encode it for inline
    display and/or pass it to save_attention_visualization() to persist
    it to disk; this function itself never touches the filesystem.
    """
    grid = attention_map
    heat_small = Image.fromarray((grid * 255).astype(np.uint8), mode="L")
    heat_full = heat_small.resize(original_image.size, resample=Image.BICUBIC)
    heat_normalized = np.clip(np.array(heat_full).astype(np.float32) / 255.0, 0, 1)

    heat_rgb = _colorize(heat_normalized)
    heat_img = Image.fromarray(heat_rgb, mode="RGB")
    original_rgb = original_image.convert("RGB")

    if not reliable:
        # BUG FIX: this used to be `heat_normalized * 0.2` (max ~20%
        # opacity, blurred hard) -- technically present, but on a real
        # photo (which already has its own lighting/texture/JPEG noise,
        # unlike a flat synthetic test image) that blend was often
        # visually indistinguishable from the plain original, which
        # reads as "the heatmap feature is broken" even though it did
        # run. A flat 0.4 MINIMUM opacity everywhere (not scaled down to
        # near-zero by heat_normalized in low-attention areas) plus a
        # smaller scaled component guarantees a visible whole-image tint
        # in every case, while still drawing no box and making no
        # specific-location claim -- "diffuse attention, no clear
        # focus" has to look like SOMETHING happened, not like nothing did.
        alpha = 0.4 + 0.2 * heat_normalized
        alpha_img = Image.fromarray((alpha * 255).astype(np.uint8), mode="L")
        alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(radius=3))
        blended = Image.composite(heat_img, original_rgb, alpha_img)

        # A colored border frame is a second, independent visual cue
        # that doesn't depend on the tint reading clearly against
        # whatever the photo's own colors happen to be -- makes it
        # unmistakable that this is "the heatmap view," not the
        # original photo, at a glance.
        draw = ImageDraw.Draw(blended)
        draw.rectangle(
            (0, 0, blended.width - 1, blended.height - 1),
            outline=(255, 165, 0), width=6,
        )
        return blended

    grid_threshold = np.percentile(grid, 100 - HIGHLIGHT_PERCENTILE)
    grid_mask = grid >= grid_threshold
    components = _connected_components(grid_mask)
    component_grid_mask = np.zeros_like(grid_mask, dtype=bool)
    if components:
        best = max(components, key=lambda comp: sum(grid[r, c] for r, c in comp))
        for r, c in best:
            component_grid_mask[r, c] = True

    component_mask_small = Image.fromarray((component_grid_mask * 255).astype(np.uint8), mode="L")
    component_mask_full = component_mask_small.resize(original_image.size, resample=Image.NEAREST)
    mask = np.array(component_mask_full) > 127

    # BUG FIX: this used to gate the whole overlay on `mask` (alpha=0
    # everywhere outside the single strongest region), so the heatmap
    # only ever colored a small boxed-in patch and the rest of the leaf
    # showed through as the plain, untouched original -- reading as
    # "the heatmap isn't scanning the full photo." A real attention
    # heatmap should show its gradient across the WHOLE image (that's
    # what makes it a heatmap rather than a crop indicator); the box
    # below already marks the single strongest region on top of that.
    # Every pixel now gets at least a 12% tint scaled up by its own
    # heat_normalized value, with extra emphasis inside the strongest
    # region so that area still reads as clearly the most attended.
    alpha = 0.12 + 0.5 * heat_normalized + np.where(mask, 0.25, 0.0)
    alpha = np.clip(alpha, 0, 1)
    alpha_img = Image.fromarray((alpha * 255).astype(np.uint8), mode="L")
    alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(radius=4))

    blended = Image.composite(heat_img, original_rgb, alpha_img)

    ys, xs = np.where(mask)
    if len(xs) > 0:
        draw = ImageDraw.Draw(blended)
        pad = 4
        box = (
            max(int(xs.min()) - pad, 0),
            max(int(ys.min()) - pad, 0),
            min(int(xs.max()) + pad, blended.width - 1),
            min(int(ys.max()) + pad, blended.height - 1),
        )
        draw.rectangle(box, outline=(255, 255, 0), width=3)

    return blended


def extract_affected_region(original_image: Image.Image, attention_map: np.ndarray, reliable: bool = True):
    """
    Crop the diseased-looking region(s) of `original_image` directly
    from the model's own attention -- not an overlay, a genuine
    sub-image cut from the ORIGINAL photo (never the heatmap). Kept
    independent of create_attention_heatmap() so this can be reused,
    unit-tested, or swapped for a different localization method later
    without touching the overlay or the results page.

    `attention_map` must be the normalized grid from
    generate_vit_attention(); `reliable` must be that same call's
    reliability verdict.

    NOTE ON THE CONFIDENCE FIGURE (measured, not assumed): an
    alternative "share of the model's total raw attention" formula was
    tried here and measured on real images -- it came out LOWER than
    this mean-of-normalized-grid formula (typically 6-30% vs. 50-90%),
    because attention rollout spreads some weight across all ~196
    patches via the residual/identity term added at every layer, so
    even a genuinely dominant region rarely captures a large share of
    the total sum. That direction was reverted rather than shipped
    silently. This function still reports mean attention strength
    inside the region, relative to the rest of THIS image's own
    attention range (see ALGORITHM below) -- see model_inference.py's
    docstring / the conversation this was tuned against for the
    full reasoning.

    ALGORITHM:
      1. Reliability gate (`reliable`) -- if the model's attention is
         essentially uniform across the photo, there is no genuine
         region to report, no matter what a threshold on the
         (always-stretched-to-0-1) normalized grid would suggest.
      2. Threshold the grid adaptively at the top HIGHLIGHT_PERCENTILE%
         of THIS image's own attention distribution (np.percentile) --
         not a fixed number, since raw attention magnitude varies image
         to image.
      3. Group thresholded patches into 4-connected components to
         separate genuinely distinct hot spots from scattered noise.
      4. Keep only components covering >= MIN_REGION_GRID_FRACTION of
         the grid -- "significant" regions, not noise that happened to
         clear the cutoff.
      5. Compute each surviving component's bounding box in patch-grid
         coordinates, scale to pixel coordinates in the ORIGINAL image
         (a small half-patch pad on every side so the crop doesn't
         hard-clip through the middle of a lesion).
      6. Crop directly from `original_image` at that box.

    Returns a list of region dicts (strongest attention first), or None
    if either the reliability gate or the significance filter finds
    nothing -- callers should show "Affected region could not be
    localized reliably" in that case, not fabricate one.

    Each region dict:
        {
            "image": PIL.Image (RGB, cropped from the ORIGINAL photo),
            "bbox": {"left": int, "top": int, "right": int, "bottom": int},
            "confidence": 87.5,  # 0-100: mean attention strength inside THIS
                                 # region -- distinct from the overall disease-
                                 # prediction confidence, which comes from
                                 # model_inference.predict()'s softmax output.
        }
    """
    if not reliable:
        return None

    grid = attention_map
    threshold = np.percentile(grid, 100 - HIGHLIGHT_PERCENTILE)
    grid_mask = grid >= threshold

    total_cells = grid.size
    components = _connected_components(grid_mask)
    significant = [c for c in components if len(c) / total_cells >= MIN_REGION_GRID_FRACTION]

    if not significant:
        return None

    significant.sort(key=lambda comp: sum(grid[r, c] for r, c in comp), reverse=True)
    significant = significant[:MAX_REGIONS]

    grid_rows, grid_cols = grid.shape
    img_w, img_h = original_image.size
    cell_w = img_w / grid_cols
    cell_h = img_h / grid_rows
    original_rgb = original_image.convert("RGB")

    regions = []
    for component in significant:
        rows = [r for r, _ in component]
        cols = [c for _, c in component]

        left = max(int(min(cols) * cell_w - cell_w * 0.5), 0)
        top = max(int(min(rows) * cell_h - cell_h * 0.5), 0)
        right = min(int((max(cols) + 1) * cell_w + cell_w * 0.5), img_w)
        bottom = min(int((max(rows) + 1) * cell_h + cell_h * 0.5), img_h)

        if right <= left or bottom <= top:
            continue  # degenerate box (shouldn't happen); skip rather than send a broken image

        cropped = original_rgb.crop((left, top, right, bottom))
        mean_attention = float(np.mean([grid[r, c] for r, c in component]))

        regions.append({
            "image": cropped,
            "bbox": {"left": left, "top": top, "right": right, "bottom": bottom},
            "confidence": round(mean_attention * 100, 2),
        })

    return regions or None


def _pil_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
    """Shared by callers that need an inline data: URI instead of/alongside a saved file."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def save_attention_visualization(heatmap, unique_id: str) -> str:
    """
    Persist the heatmap overlay to static/generated/attention_heatmap_<unique_id>.jpg
    so it's reachable by URL (e.g. for a server-rendered results page),
    alongside whatever in-memory/base64 use the caller also makes of it.

    `heatmap` may be a PIL.Image (from create_attention_heatmap()) or an
    already-base64-encoded PNG string -- accepting both means this can
    be bolted onto the existing base64-based JSON flow without having
    to change what create_attention_heatmap() returns everywhere else.

    `unique_id` should be unique per request (e.g. uuid4().hex, or
    "<user_id>_<timestamp>") so concurrent users' generated images never
    collide or overwrite each other -- this function does not invent
    one itself, since the caller (detection.py) already mints a UUID
    per upload for the temp file and can reuse it here.

    Returns the file's URL path (e.g. "static/generated/attention_heatmap_<id>.jpg"),
    or None if saving fails -- a failure here must never break the
    prediction response, so callers should treat None as "no saved
    file available" and fall back to whatever inline image data they
    already have.
    """
    try:
        image = heatmap if isinstance(heatmap, Image.Image) else Image.open(io.BytesIO(base64.b64decode(heatmap)))
        filename = f"attention_heatmap_{unique_id}.jpg"
        path = os.path.join(GENERATED_DIR, filename)
        image.convert("RGB").save(path, format="JPEG", quality=90)
        return path.replace(os.sep, "/")
    except Exception as e:
        logger.error(f"Failed to save attention heatmap for {unique_id}: {e}")
        return None


def save_affected_region(affected_region_image, unique_id: str, index: int = 0) -> str:
    """
    Persist one cropped affected-region image to
    static/generated/affected_region_<unique_id>.jpg (or
    ..._<unique_id>_<index>.jpg for the 2nd/3rd region when
    extract_affected_region() returns more than one).

    Same accepted-input and failure contract as
    save_attention_visualization(): PIL.Image or base64 PNG string in,
    file path or None out, never raises.
    """
    try:
        image = affected_region_image if isinstance(affected_region_image, Image.Image) else Image.open(
            io.BytesIO(base64.b64decode(affected_region_image))
        )
        suffix = f"_{index}" if index else ""
        filename = f"affected_region_{unique_id}{suffix}.jpg"
        path = os.path.join(GENERATED_DIR, filename)
        image.convert("RGB").save(path, format="JPEG", quality=90)
        return path.replace(os.sep, "/")
    except Exception as e:
        logger.error(f"Failed to save affected region {index} for {unique_id}: {e}")
        return None
