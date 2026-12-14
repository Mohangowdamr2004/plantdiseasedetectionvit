"""
build_unsup_crop_set.py  (Priority 1: a separate, independent evaluation set for UNSUPPORTED CROPS)
--------------------------------------------------------------------------------------------------
Source: PlantSeg (LFTTim/plantseg_disease_segmentation, cc-by-nc-nd-4.0, research use) images of host plants that are NOT among the 14 supported crops.
These rows were skipped by ml/realworld/build_dataset.py ("another crop: not needed"), so no model, threshold or gate of this project has ever seen them.
(zucchini = squash and grapevine = grape ARE supported crops and are excluded.)

Split by CROP (not by image): crops are assigned to `dev` (used to fit the new crop gate) or `test` (evaluate once, unseen crops), so the test measures
generalisation to crops the gate was never fitted on. Images are exact-deduplicated (SHA-256) and capped per crop.
Output: ml/realworld/data_v4/unsup_crop/<crop>/*.jpg + ml/realworld/data_v4/unsup_crop_manifest.csv   (near-duplicate check against the old sets is done after CLIP extraction)
    python -m ml.realworld.v4.build_unsup_crop_set
"""
import csv
import glob
import hashlib
import io
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from ml.common.plantvillage_data import PROJECT_ROOT

CACHE = Path.home() / ".cache" / "huggingface" / "hub"
OUT = PROJECT_ROOT / "ml" / "realworld" / "data_v4"
SUPPORTED_HOSTS = {"apple", "bell pepper", "blueberry", "cherry", "citrus", "corn", "grape", "grapevine", "peach", "potato", "raspberry", "soybean", "squash", "zucchini", "strawberry", "tomato"}
CAP = 120
# crops fixed by hand BEFORE looking at any model result: alternate by size order so both halves contain big and small crops, leaf-vegetables and field crops
DEV_CROPS = {"wheat", "cucumber", "cabbage", "plum", "tobacco", "carrot", "lettuce", "ginger", "celery", "maple"}
TEST_CROPS = {"banana", "coffee", "bean", "garlic", "rice", "eggplant", "broccoli", "cauliflower", "basil"}


def main():
    files = sorted(glob.glob(str(CACHE / "datasets--LFTTim--plantseg_disease_segmentation" / "snapshots" / "*" / "data" / "train-*.parquet")))
    seen, per, rows = set(), {}, []
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["image", "plant", "disease", "split"])
            for i in range(t.num_rows):
                plant = str(t.column("plant")[i].as_py()).strip().lower()
                if plant in SUPPORTED_HOSTS or plant not in (DEV_CROPS | TEST_CROPS):
                    continue
                if per.get(plant, 0) >= CAP:
                    continue
                raw = t.column("image")[i].as_py()["bytes"]
                h = hashlib.sha256(raw).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                try:
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                except Exception:
                    continue
                if im.width < 64 or im.height < 64:
                    continue
                d = OUT / "unsup_crop" / plant.replace(" ", "_")
                d.mkdir(parents=True, exist_ok=True)
                p = d / f"{h[:16]}.jpg"
                if max(im.size) > 1024:
                    im.thumbnail((1024, 1024))
                im.save(p, quality=92)
                per[plant] = per.get(plant, 0) + 1
                rows.append({"path": p.relative_to(PROJECT_ROOT).as_posix(), "crop": plant, "condition": str(t.column("disease")[i].as_py()), "half": "dev" if plant in DEV_CROPS else "test", "sha256": h})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "unsup_crop_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "crop", "condition", "half", "sha256"])
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "images", dict(sorted(per.items())))


if __name__ == "__main__":
    main()
