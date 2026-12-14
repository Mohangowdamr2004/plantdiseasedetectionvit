"""
preprocessing.py
-----------------
Image validation and preprocessing utilities for the plant-disease
detection pipeline.

This is deliberately kept separate from model_inference.py: "is this a
usable image?" (right format, not corrupt, not tiny) is a different
question from "what does the model think of it?", and splitting them
makes each easier to unit-test and easier to explain to an evaluator.

NOTE ON "BGR -> RGB": the original project brief assumed an OpenCV
(cv2) preprocessing step, since cv2 loads images as BGR by default.
This codebase uses Pillow (PIL) instead of OpenCV throughout, and PIL
already loads images as RGB, so there is no BGR conversion to do here.
That's a deliberate dependency choice (one less heavy library to
install on a mid-range laptop), documented here so it's easy to defend
in a viva if asked "where's the BGR->RGB step?".
"""

import logging

from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

# Formats accepted from the upload / camera-capture flow.
ALLOWED_FORMATS = {"JPEG", "PNG"}
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

# ASSUMPTION: below this resolution a leaf photo rarely has enough
# lesion detail for the ViT model to say anything useful. Tune this
# once real evaluation photos are available.
MIN_DIMENSION_PX = 64


class ImageValidationError(ValueError):
    """
    Raised whenever an uploaded/captured image fails validation.

    Kept as its own exception type (rather than a bare ValueError) so
    app.py can catch it specifically and turn it into a clean 400
    JSON response, instead of a generic 500.
    """


def allowed_file(filename: str) -> bool:
    """Cheap extension check, before we even try to open the file."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def load_and_validate_image(image_path: str) -> Image.Image:
    """
    Open an image from disk, verify it's a real, supported image, and
    return it as an RGB PIL.Image ready for the model.

    Raises ImageValidationError (with a user-facing message) on any
    problem: wrong format, corrupt file, or too small.
    """
    try:
        probe = Image.open(image_path)
        probe.verify()  # cheap corruption check; does not decode pixel data
    except (UnidentifiedImageError, OSError):
        raise ImageValidationError(
            "This file doesn't look like a valid image. Please upload a JPG or PNG."
        )

    # img.verify() leaves the file handle unusable for further reads,
    # so we re-open it here to actually work with the image.
    img = Image.open(image_path)

    if img.format not in ALLOWED_FORMATS:
        raise ImageValidationError(
            f"Unsupported image format '{img.format}'. Please upload a JPG or PNG."
        )

    width, height = img.size
    if width < MIN_DIMENSION_PX or height < MIN_DIMENSION_PX:
        raise ImageValidationError(
            f"Image is too small ({width}x{height}px). Please upload a clearer, "
            "closer photo of the leaf."
        )

    # ViT models expect RGB; some phone photos / PNG screenshots come
    # in as CMYK or with an alpha channel. Normalize once, here, so
    # nothing downstream has to think about image mode again.
    if img.mode != "RGB":
        img = img.convert("RGB")

    logger.info(f"Validated image: {width}x{height}px, format={img.format}")
    return img
