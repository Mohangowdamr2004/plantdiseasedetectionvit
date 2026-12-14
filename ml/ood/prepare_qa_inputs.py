"""
prepare_qa_inputs.py -- writes the input files for frontend-react/qa/browser_qa_validation.mjs into a directory.
Selection is deterministic and does NOT look at any model outcome: the first N images of each category in the TEST half of the unrelated
collection (manifest order), the healthy-apple reference photograph, a blurred and a low-resolution copy of it, and a text file named leaf.jpg.

    python -m ml.ood.prepare_qa_inputs <out_dir> [images_per_category=5]
"""

import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageFilter

from ml.common.plantvillage_data import PROJECT_ROOT

CATS = ["flowers", "animals", "humans", "buildings", "ground_soil", "unfamiliar_leaves"]


def main():
    out = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(PROJECT_ROOT / "ml/ood/collection/manifest.csv", encoding="utf-8")))
    inputs = {"categories": {}}
    for c in CATS:
        inputs["categories"][c] = [str(PROJECT_ROOT / r["path"]) for r in rows if r["category"] == c and r["half"] == "test"][:n]
    apple = PROJECT_ROOT / "backend" / "reference_images" / "apple.jpg"
    inputs["healthy_apple"] = str(apple)
    inputs["diseased"] = str(PROJECT_ROOT / "MP_dataset" / "Apple___Cedar_apple_rust" / "8817af29-8b64-4fae-be6d-f05a2eed6b85___FREC_C.Rust 3695.JPG")
    img = Image.open(apple).convert("RGB")
    img.filter(ImageFilter.GaussianBlur(8)).save(out / "apple_blurred_sigma8.jpg", quality=92)
    qs = json.load(open(PROJECT_ROOT / "ml/reports/ood/quality_study.json", encoding="utf-8")) if (PROJECT_ROOT / "ml/reports/ood/quality_study.json").is_file() else {}
    side = max(64, (qs.get("min_side", 128) // 2))
    img.resize((side, side), Image.LANCZOS).save(out / f"apple_lowres_{side}px.jpg", quality=92)
    inputs["blurred"], inputs["lowres"] = str(out / "apple_blurred_sigma8.jpg"), str(out / f"apple_lowres_{side}px.jpg")
    (out / "leaf.jpg").write_text("this is not an image", encoding="utf-8")
    inputs["unreadable"] = str(out / "leaf.jpg")
    json.dump(inputs, open(out / "qa_inputs.json", "w", encoding="utf-8"), indent=2)
    print("wrote", out / "qa_inputs.json", {c: len(v) for c, v in inputs["categories"].items()})


if __name__ == "__main__":
    main()
