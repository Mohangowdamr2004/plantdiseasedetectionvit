"""
image_utils.py
--------------
Validation of uploaded images. Images are decoded from the request bytes in memory, so no
temporary files are created (nothing to leak, nothing to clean up).
"""

import io

from PIL import Image, UnidentifiedImageError, ImageOps


class ImageValidationError(ValueError):
    """User-facing validation failure. `code` is a stable machine-readable string."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def extension_of(filename):
    return filename.rsplit(".", 1)[1].lower() if filename and "." in filename else ""


def load_validated_image(file_storage, config):
    """
    Validates a werkzeug FileStorage and returns an RGB PIL image.
    Checks: present, extension, non-empty, real image (Pillow verify), allowed format,
    pixel budget, minimum size. Raises ImageValidationError.
    """
    if file_storage is None or not file_storage.filename:
        raise ImageValidationError("missing_image", "No image was uploaded. Send a multipart form field named 'image'.")
    if extension_of(file_storage.filename) not in config["ALLOWED_EXTENSIONS"]:
        raise ImageValidationError(
            "unsupported_extension",
            f"Unsupported file type. Allowed: {', '.join(sorted(config['ALLOWED_EXTENSIONS']))}.")
    data = file_storage.read()
    if not data:
        raise ImageValidationError("empty_file", "The uploaded file is empty.")

    Image.MAX_IMAGE_PIXELS = config["MAX_IMAGE_PIXELS"]
    try:
        with Image.open(io.BytesIO(data)) as probe:
            # explicit pixel budget (Pillow itself only warns between 1x and 2x MAX_IMAGE_PIXELS)
            if probe.size[0] * probe.size[1] > config["MAX_IMAGE_PIXELS"]:
                raise ImageValidationError("image_too_large", "The image has too many pixels.")
            probe.verify()
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.load()
    except Image.DecompressionBombError:
        raise ImageValidationError("image_too_large", "The image has too many pixels.")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise ImageValidationError("invalid_image", "This file is not a valid image (corrupt or not an image).")

    if fmt not in config["ALLOWED_IMAGE_FORMATS"]:
        raise ImageValidationError("unsupported_format", f"Unsupported image format '{fmt}'. Use JPG, PNG or WEBP.")
    w, h = img.size
    if min(w, h) < config["MIN_IMAGE_DIMENSION"]:
        raise ImageValidationError(
            "image_too_small", f"Image is too small ({w}x{h}px). Upload a clearer, closer photo of the leaf.")
    try:        # phone / camera photographs are often stored sideways with an EXIF Orientation tag: analyse the photograph the way it is DISPLAYED (upright), so the preview, the model input and the heat-map agree
        img = ImageOps.exif_transpose(img)
    except Exception:  # noqa: BLE001 -- a damaged EXIF block must never reject an otherwise readable image
        pass
    return img.convert("RGB")
