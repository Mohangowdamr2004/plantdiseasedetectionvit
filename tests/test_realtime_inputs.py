"""Real-time input handling (Priority 4): orientation (EXIF), resolution, format and preprocessing of photographs as they arrive from a desktop upload or a phone / camera.
Unit tests on the decoder, plus real-checkpoint API tests on a real photograph. Predictions come from the loaded checkpoints; nothing is stubbed."""
import io
import shutil

import pytest
from PIL import Image

from tests.conftest import ROOT

PHOTO = ROOT / "ml" / "field" / "data" / "plantwild" / "pw_strawberry_leaf_scorch_0004.jpg"
NEEDED = [PHOTO, ROOT / "ml/vit/runs/vit_b16_rw_v3/best/model.safetensors", ROOT / "backend/analysis_config_v3.json", ROOT / "backend/rag_store/meta.json"]
needs = pytest.mark.skipif(not all(p.is_file() for p in NEEDED), reason="real photograph / v3 checkpoints missing")
CID = {"X-Client-Id": "realtime-test-client-01"}
# EXIF Orientation value -> the transform that was applied to the UPRIGHT picture to produce the stored (sideways) pixels, so that exif_transpose restores the upright picture
STORE_AS = {2: Image.FLIP_LEFT_RIGHT, 3: Image.ROTATE_180, 4: Image.FLIP_TOP_BOTTOM, 5: Image.TRANSPOSE, 6: Image.ROTATE_90, 7: Image.TRANSVERSE, 8: Image.ROTATE_270}


def jpeg_bytes(img, orientation=None, quality=95):
    buf = io.BytesIO()
    exif = Image.Exif()
    if orientation:
        exif[274] = orientation
    img.save(buf, format="JPEG", quality=quality, exif=exif)
    return buf.getvalue()


class _FS:       # minimal werkzeug FileStorage stand-in for the decoder
    def __init__(self, data, name):
        self.filename, self._d = name, data

    def read(self):
        return self._d


def _marked_picture():
    """An asymmetric upright picture: a red block in the top-left corner of a green landscape picture."""
    im = Image.new("RGB", (320, 240), (40, 160, 60))
    for x in range(0, 80):
        for y in range(0, 60):
            im.putpixel((x, y), (230, 20, 20))
    return im


@pytest.mark.parametrize("orientation", sorted(STORE_AS))
def test_exif_orientation_is_applied_so_the_analysed_image_is_the_displayed_one(orientation):
    from backend.config import Config
    from backend.utils.image_utils import load_validated_image
    upright = _marked_picture()
    stored = upright.transpose(STORE_AS[orientation])
    cfg = {k: getattr(Config, k) for k in dir(Config) if k.isupper()}
    out = load_validated_image(_FS(jpeg_bytes(stored, orientation), "x.jpg"), cfg)
    assert out.size == upright.size                                   # sideways storage (240x320) restored to landscape
    r, g, b = out.getpixel((10, 10))
    assert r > 180 and g < 80 and b < 80                              # the red block is top-left again
    r, g, b = out.getpixel((300, 220))
    assert g > 120 and r < 100                                        # and the opposite corner is green


def test_a_damaged_exif_block_never_rejects_a_readable_image():
    from backend.config import Config
    from backend.utils.image_utils import load_validated_image
    data = bytearray(jpeg_bytes(_marked_picture(), 6))
    i = data.find(b"Exif\x00\x00")
    assert i > 0
    data[i + 6:i + 14] = b"\xff" * 8                                  # corrupt the TIFF header of the EXIF block
    cfg = {k: getattr(Config, k) for k in dir(Config) if k.isupper()}
    out = load_validated_image(_FS(bytes(data), "x.jpg"), cfg)
    assert out.mode == "RGB" and min(out.size) >= 64


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from backend.app import create_app
    tmp = tmp_path_factory.mktemp("rt")
    shutil.copytree(ROOT / "backend" / "rag_store", tmp / "rag_store")
    app = create_app({"TESTING": True, "DEVICE": "cpu", "HISTORY_DB": tmp / "h.db", "FEEDBACK_DB": tmp / "f.db", "FEEDBACK_IMAGES_DIR": tmp / "fi", "RAG_STORE_DIR": tmp / "rag_store"})
    yield app.test_client()
    app.extensions["plantify"]["analysis"].close()


def post(c, data, name="x.jpg", url="/api/disease/analyze", **extra):
    return c.post(url, data={"image": (io.BytesIO(data), name), **extra}, content_type="multipart/form-data", headers=CID)


@needs
@pytest.mark.parametrize("orientation", [6, 8, 3])
def test_a_sideways_phone_photograph_gives_the_same_result_as_the_upright_one(client, orientation):
    upright = Image.open(PHOTO).convert("RGB")
    ref = post(client, jpeg_bytes(upright), explain="false")
    got = post(client, jpeg_bytes(upright.transpose(STORE_AS[orientation]), orientation), explain="false")
    assert ref.status_code == got.status_code == 200
    a, b = ref.get_json()["data"], got.get_json()["data"]
    assert a["status"] == b["status"] and (a["candidate"] or {}).get("raw_label") == (b["candidate"] or {}).get("raw_label")
    ca, cb = (a["candidate"] or {}).get("calibrated_confidence"), (b["candidate"] or {}).get("calibrated_confidence")
    assert ca is not None and abs(ca - cb) < 0.05                    # same photograph, only re-encoded: confidence agrees (JPEG recompression noise only)


@needs
def test_resolutions_formats_and_alpha_channels_are_handled_without_a_server_error(client):
    base = Image.open(PHOTO).convert("RGB")
    cases = []
    for side in (96, 224, 640, 2400):                                     # tiny / model size / typical / large phone-camera frame
        im = base.resize((side, int(side * base.height / base.width)))
        cases.append((f"{side}px", jpeg_bytes(im), "x.jpg"))
    buf = io.BytesIO()
    base.convert("RGBA").save(buf, format="PNG")
    cases.append(("png+alpha", buf.getvalue(), "x.png"))
    buf = io.BytesIO()
    base.save(buf, format="WEBP")
    cases.append(("webp", buf.getvalue(), "x.webp"))
    for label, data, name in cases:
        for url in ("/api/disease/analyze", "/api/disease/predict"):
            r = post(client, data, name, url, **({"model": "vit_rw_v3"} if url.endswith("predict") else {"explain": "false"}))
            assert r.status_code == 200, (label, url, r.get_json())
            d = r.get_json()["data"]
            if url.endswith("analyze"):
                assert d["status"] in ("CONFIRMED", "UNCERTAIN", "REJECTED"), label
            else:
                assert d["validation"]["state"], label


@needs
def test_too_small_corrupt_and_wrong_type_files_get_a_clean_client_error(client):
    tiny = jpeg_bytes(Image.new("RGB", (32, 32), (10, 120, 30)))
    r = post(client, tiny)
    assert r.status_code == 400 and "small" in r.get_json()["error"]["message"].lower()
    r = post(client, b"not an image at all")
    assert r.status_code == 400
    r = post(client, b"GIF89a....", "x.gif")
    assert r.status_code == 400
    r = post(client, b"")
    assert r.status_code == 400
