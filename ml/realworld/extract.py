"""
extract.py -- caches, per named image set (ml/realworld/sets.py), everything later stages need so that calibration / verification / retrieval experiments never re-run models:

  <set>.npz                    CLIP ViT-B/32 image embedding (512-d), zero-shot plant-presence prompt probabilities, quality metrics (min side, sharpness, brightness)
  <set>__<model_id>.npz        logits for the full image and its horizontal flip, penultimate embedding (full image)

Model ids are listed in MODELS (v1 = the original checkpoints, READ ONLY; v2 = the real-world fine-tuned checkpoints).
    python -m ml.realworld.extract --models vit_v1 mobilenetv2_v1 cnn_v1 --sets rw_val_policy rw_test
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.evaluation.evaluate_model import load_for_eval
from ml.ood.embedding import FeatureTap
from ml.ood.plant_presence import PlantPresenceDetector
from ml.ood.quality import brightness, min_side, sharpness
from ml.realworld.sets import FEATURES, SET_NAMES
from ml.realworld.v4.sets_v4 import get_set   # v4 names + delegation to ml.realworld.sets.get_set (that file is frozen and must stay byte-identical)

MODELS = {   # id -> (kind, checkpoint relative to project root)
    "vit_v1": ("vit", "ml/vit/runs/vit_b16_v1/best"),
    "mobilenetv2_v1": ("mobilenetv2", "ml/mobilenet/runs/mnv2_v1/best.pt"),
    "cnn_v1": ("cnn", "ml/cnn/runs/cnn_v1/best.pt"),
    "vit_rw_v2": ("vit", "ml/vit/runs/vit_b16_rw_v2/best"),
    "mobilenetv2_rw_v2": ("mobilenetv2", "ml/mobilenet/runs/mnv2_rw_v2/best.pt"),
    "cnn_rw_v2": ("cnn", "ml/cnn/runs/cnn_rw_v2/best.pt"),
    "vit_rw_v3": ("vit", "ml/vit/runs/vit_b16_rw_v3/best"),
    "mobilenetv2_rw_v3": ("mobilenetv2", "ml/mobilenet/runs/mnv2_rw_v3/best.pt"),
    "cnn_rw_v3": ("cnn", "ml/cnn/runs/cnn_rw_v3/best.pt"),
}


class Paths(Dataset):
    def __init__(self, paths, tf, flip=False):
        self.paths, self.tf, self.flip = paths, tf, flip

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        x = self.tf(img)
        return (x, torch.flip(x, dims=[2])) if self.flip else x


def clip_pass(name, d, det):
    out = FEATURES / f"{name}.npz"
    if out.exists():
        return
    t0 = time.time()
    embs, probs, q = [], [], []
    for i in range(0, len(d["paths"]), 64):
        imgs = []
        for p in d["paths"][i:i + 64]:
            with Image.open(p) as im:
                img = im.convert("RGB")
            imgs.append(img)
            q.append((min_side(img), sharpness(img), brightness(img)))
        e, pr = det.embed_and_probs(imgs)
        embs.append(e), probs.append(pr)
    np.savez(out, paths=np.asarray(d["paths"]), labels=np.asarray(d["labels"]), dataset=np.asarray(d["dataset"]), clip_emb=np.concatenate(embs), clip_probs=np.concatenate(probs),
             quality=np.asarray(q, dtype=np.float64))
    print(f"  {name}: CLIP+quality {len(d['paths'])} images, {time.time() - t0:.0f}s", flush=True)


def view_paths(name, d, view):
    """paths of the localised leaf crop / masked leaf (ml/realworld/localize_views.py); images without a detected leaf keep their original path."""
    import csv
    m = {r["path"]: r["crop_path" if view == "crop" else "masked_path"] for r in csv.DictReader(open(PROJECT_ROOT / "ml/realworld/crops" / f"{name}.csv", encoding="utf-8"))}
    return [m[p] for p in d["paths"]]


def model_pass(name, d, mid, loaded, device, bs, workers, view="full", pin=False):
    out = FEATURES / (f"{name}__{mid}.npz" if view == "full" else f"{name}__{mid}__{view}.npz")
    if out.exists():
        return
    if view != "full":
        d = {**d, "paths": view_paths(name, d, view)}
    fn, model, info = loaded
    tf = T.Compose([T.Resize((info["image_size"], info["image_size"]), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize(info["mean"], info["std"])])
    loader = DataLoader(Paths(d["paths"], tf, flip=True), batch_size=bs, num_workers=workers, pin_memory=pin and device.type == "cuda")
    t0 = time.time()
    lg, lgf, ft = [], [], []
    with torch.no_grad(), FeatureTap(model) as tap:
        for x, xf in loader:
            lg.append(fn(x.to(device, non_blocking=True)).float().cpu().numpy())
            ft.append(tap.feat.float().cpu().numpy())
            lgf.append(fn(xf.to(device, non_blocking=True)).float().cpu().numpy())
    arrays = dict(logits=np.concatenate(lg), logits_flip=np.concatenate(lgf), feat=np.concatenate(ft).astype(np.float32))
    n = len(d["paths"])
    assert all(len(v) == n for v in arrays.values()) and all(np.isfinite(v).all() for v in arrays.values()), f"{name} x {mid}: wrong row count or non-finite values"
    tmp = out.with_name(out.stem + ".tmp.npz")     # atomic: a crash can never leave a half-written feature file under the final name
    np.savez(tmp, **arrays)
    os.replace(tmp, out)
    print(f"  {name} x {mid}: {len(d['paths'])} images, {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--sets", nargs="*", default=SET_NAMES)
    ap.add_argument("--clip", action="store_true", help="also (re)compute the CLIP/quality cache of the sets")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pin", action="store_true", help="pin host memory in the loader (off by default: it was the allocation that failed with CUDA OOM on the 4 GB card)")
    ap.add_argument("--view", default="full", choices=["full", "crop", "masked"])
    args = ap.parse_args()
    FEATURES.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = {n: get_set(n) for n in args.sets}
    if args.clip or not args.models:
        det = PlantPresenceDetector(device)
        for n, d in sets.items():
            clip_pass(n, d, det)
        del det
    for mid in args.models:
        kind, ckpt = MODELS[mid]
        loaded = load_for_eval(kind, PROJECT_ROOT / ckpt, device)
        for n, d in sets.items():
            model_pass(n, d, mid, loaded, device, 16 if kind == "vit" else 64, args.workers, args.view, args.pin)
        del loaded
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
