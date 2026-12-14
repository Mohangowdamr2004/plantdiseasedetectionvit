"""
extract_field_features.py
-------------------------
Computes and caches, per evaluation set, everything the image-aware analysis pipeline needs (so tuning and evaluation never re-run the models):

  quality        min side, sharpness, brightness
  localizer      leaf found?, bbox, leaf fraction, full-frame?   (+ crop / masked images saved under ml/field/crops/<set>/)
  CLIP           512-d image embedding (visual retrieval + domain check) and the plant-presence prompt probabilities
  classifiers    logits for ViT-B/16, MobileNetV2 and the custom CNN on three views: full image, leaf crop, leaf crop on neutral background
                 (+ the penultimate embedding for the full and crop views)

Sets: the external field datasets (ml/field/data/manifest.csv), the PlantVillage reference subset, a PlantVillage validation sample, the PlantVillage
test split and the unrelated-image collection (ml/ood/collection). No checkpoint is modified; no training.

    python -m ml.field.extract_field_features --sets plantdoc_train plantdoc_test ...
Writes ml/field/features/<set>.npz
"""

import argparse
import csv
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping, load_split
from ml.evaluation.evaluate_model import load_for_eval
from ml.field.leaf_localizer import localize
from ml.ood.embedding import extract, make_transform
from ml.ood.extract_features import MODELS, stratified_subset
from ml.ood.plant_presence import PlantPresenceDetector
from ml.ood.quality import brightness, min_side, sharpness

FEATURES = PROJECT_ROOT / "ml" / "field" / "features"
CROPS = PROJECT_ROOT / "ml" / "field" / "crops"
FIELD_DATASETS = ["plantdoc_train", "plantdoc_test", "plantpathology2021", "digigreen", "plantwild"]
OWN_MODELS = ["vit", "mobilenetv2", "cnn"]


def set_paths(name, class_to_index):
    """-> (paths, labels (class index or -1), extra dict of per-image columns)"""
    if name in FIELD_DATASETS:
        rows = [r for r in csv.DictReader(open(PROJECT_ROOT / "ml/field/data/manifest.csv", encoding="utf-8")) if r["dataset"] == name]
        return ([str(PROJECT_ROOT / r["path"]) for r in rows], [class_to_index.get(r["label"], -1) for r in rows],
                {"supported": [int(r["supported"]) for r in rows], "source_category": [r["source_category"] for r in rows]})
    if name == "unrelated":
        rows = list(csv.DictReader(open(PROJECT_ROOT / "ml/ood/collection/manifest.csv", encoding="utf-8")))
        return [str(PROJECT_ROOT / r["path"]) for r in rows], [-1] * len(rows), {"supported": [0] * len(rows), "source_category": [r["category"] for r in rows],
                                                                              "half": [r["half"] for r in rows]}
    train, _ = load_split("train")
    if name == "pv_ref":      # 30 images per class of the TRAIN split: the lab-photograph part of the reference-image index
        sub = stratified_subset(train, 36 * 30, seed=7)
        return [s.path for s in sub], [s.label for s in sub], {"supported": [1] * len(sub), "source_category": [s.label_name for s in sub]}
    if name == "pv_val":      # 3,000-image sample of the validation split (pipeline thresholds on in-distribution images)
        val, _ = load_split("val")
        sub = random.Random(3).sample(val, 3000)
        return [s.path for s in sub], [s.label for s in sub], {"supported": [1] * len(sub), "source_category": [s.label_name for s in sub]}
    if name == "pv_test":     # held-out test split, evaluation only
        test, _ = load_split("test", allow_test=True)
        return [s.path for s in test], [s.label for s in test], {"supported": [1] * len(test), "source_category": [s.label_name for s in test]}
    raise KeyError(name)


def analyse_image(args):
    path, crop_dir = args
    with Image.open(path) as im:
        img = im.convert("RGB")
    q = (min_side(img), sharpness(img), brightness(img))
    loc = localize(img)
    stem = Path(path).stem
    if loc["full_frame"] or not loc["found"]:
        crop_p = masked_p = path
    else:
        crop_p, masked_p = str(Path(crop_dir) / f"{stem}_crop.jpg"), str(Path(crop_dir) / f"{stem}_masked.jpg")
        loc["crop"].save(crop_p, quality=92)
        loc["masked"].save(masked_p, quality=92)
    return q, (int(loc["found"]), loc["leaf_fraction"], int(loc["full_frame"]), *loc["bbox"]), crop_p, masked_p


def run(name, class_to_index, clip, models, workers=4, batch=32):
    out_f = FEATURES / f"{name}.npz"
    if out_f.exists():
        print(name, "cached", flush=True)
        return
    t0 = time.time()
    paths, labels, extra = set_paths(name, class_to_index)
    crop_dir = CROPS / name
    crop_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(analyse_image, [(p, str(crop_dir)) for p in paths], chunksize=16))
    quality = np.array([r[0] for r in res], dtype=np.float64)
    loc = np.array([r[1] for r in res], dtype=np.float64)
    crop_paths, masked_paths = [r[2] for r in res], [r[3] for r in res]
    print(f"{name}: {len(paths)} images; localizer found {int(loc[:, 0].sum())}, full-frame {int(loc[:, 2].sum())}  ({time.time() - t0:.0f}s)", flush=True)
    # CLIP embedding + plant-presence probabilities (full image)
    embs, probs = [], []
    for i in range(0, len(paths), 64):
        imgs = []
        for p in paths[i:i + 64]:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))
        e, pr = clip.embed_and_probs(imgs)
        embs.append(e)
        probs.append(pr)
    data = {"paths": np.asarray(paths), "labels": np.asarray(labels), "quality": quality, "loc": loc, "clip_emb": np.concatenate(embs), "clip_probs": np.concatenate(probs)}
    for k, v in extra.items():
        data[k] = np.asarray(v)
    for mname, (fn, model, info, tf, device) in models.items():
        feats, logits = extract(fn, model, paths, tf, device, batch, workers)
        data[f"{mname}_full_logits"], data[f"{mname}_full_feat"] = logits, feats
        for variant, plist in (("crop", crop_paths), ("masked", masked_paths)):
            # only images whose crop actually differs from the original are re-run; the others reuse the full-image result
            diff = [i for i, (a, b) in enumerate(zip(plist, paths)) if a != b]
            lg, ft = logits.copy(), feats.copy()
            if diff:
                f2, l2 = extract(fn, model, [plist[i] for i in diff], tf, device, batch, workers)
                lg[diff], ft[diff] = l2, f2
            data[f"{mname}_{variant}_logits"] = lg
            if variant == "crop":
                data[f"{mname}_crop_feat"] = ft
    FEATURES.mkdir(parents=True, exist_ok=True)
    np.savez(out_f, **data)
    print(f"{name}: done in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    args = ap.parse_args()
    _, c2i = load_class_mapping()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = PlantPresenceDetector(device)
    models = {}
    for m in OWN_MODELS:
        kind, ckpt = MODELS[m]
        fn, model, info = load_for_eval(kind, PROJECT_ROOT / ckpt, device)
        models[m] = (fn, model, info, make_transform(info["image_size"], info["mean"], info["std"]), device)
    for name in args.sets:
        run(name, c2i, clip, models)


if __name__ == "__main__":
    main()
