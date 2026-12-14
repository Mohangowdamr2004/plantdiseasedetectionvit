"""
localize_views.py  (Phase 3: "leaf localisation and background handling")
-------------------------------------------------------------------------
Runs the project's existing leaf localiser (ml/field/leaf_localizer.py: HSV plant mask + GrabCut) on the validation / test photographs and stores, per image, the leaf CROP
(the tight bounding box around the leaf, with margin) and the MASKED version (leaf on a neutral background) under ml/realworld/crops/<set>/. The classifiers are then evaluated on
these views (ml.realworld.extract --view crop|masked) and the view is chosen on rw_val_policy only.
    python -m ml.realworld.localize_views --sets rw_val_policy rw_test
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.field.leaf_localizer import localize
from ml.realworld.sets import get_set

CROPS = PROJECT_ROOT / "ml" / "realworld" / "crops"


def one(args):
    path, out_dir = args
    with Image.open(path) as im:
        img = im.convert("RGB")
    loc = localize(img)
    stem = Path(path).stem
    if loc["full_frame"] or not loc["found"]:
        return path, path, path, int(loc["found"]), float(loc["leaf_fraction"]), int(loc["full_frame"])
    c, m = Path(out_dir) / f"{stem}_crop.jpg", Path(out_dir) / f"{stem}_masked.jpg"
    loc["crop"].save(c, quality=92)
    loc["masked"].save(m, quality=92)
    return path, str(c), str(m), int(loc["found"]), float(loc["leaf_fraction"]), int(loc["full_frame"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["rw_val_policy", "rw_test"])
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    for name in args.sets:
        out_dir = CROPS / name
        out_dir.mkdir(parents=True, exist_ok=True)
        d = get_set(name)
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(one, [(p, str(out_dir)) for p in d["paths"]], chunksize=16))
        with open(CROPS / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "crop_path", "masked_path", "found", "leaf_fraction", "full_frame"])
            w.writerows(res)
        print(name, len(res), "images; leaf found", sum(r[3] for r in res), "full-frame", sum(r[5] for r in res), flush=True)


if __name__ == "__main__":
    main()
