"""
tta_views.py -- V7 experiment E3: does scale / crop test-time augmentation help real photographs?

Hypothesis: photographs in which the leaf is small or off-centre are classified better when the models also see a centre crop (the part of the frame the leaf usually occupies).
Views per image (both models, original + horizontally flipped): full (cached from V3, the served view), centre crop 85 %, centre crop 70 %.
Fit set: v3_val_policy; report set: v3_dev_test (development, NOT independent).  Nothing is trained.  Output: ml/reports/v7/tta/<set>__<view>.npz (resumable).
    python -m ml.realworld.v7.tta_views
"""
import argparse
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.evaluation.evaluate_model import load_for_eval
from ml.realworld.extract import MODELS
from ml.realworld.v6.posthoc import load

OUT = PROJECT_ROOT / "ml" / "reports" / "v7" / "tta"
VIEWS = {"crop85": 0.85, "crop70": 0.70}


class CropDs(Dataset):
    def __init__(self, paths, frac, tfs):
        self.paths, self.frac, self.tfs = paths, frac, tfs

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        w, h = img.size
        cw, ch = int(w * self.frac), int(h * self.frac)
        l, t = (w - cw) // 2, (h - ch) // 2
        img = img.crop((l, t, l + cw, t + ch))
        xs = [tf(img) for tf in self.tfs]
        return tuple(xs) + tuple(torch.flip(x, dims=[2]) for x in xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=["v3_val_policy", "v3_dev_test"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--subsample", type=int, default=0, help="for the sets named in --subsample-sets: use a fixed random subset of this size (seed 20261117); the indices are stored in the output")
    ap.add_argument("--subsample-sets", nargs="*", default=[])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = {}
    for mid in ("vit_rw_v3", "mobilenetv2_rw_v3"):
        kind, ck = MODELS[mid]
        loaded[mid] = load_for_eval(kind, PROJECT_ROOT / ck, device)
        loaded[mid][1].eval()
    tfs = [T.Compose([T.Resize((i["image_size"], i["image_size"]), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize(i["mean"], i["std"])])
           for (_, _, i) in loaded.values()]
    for sname in args.sets:
        D = load(sname)
        paths = [str(p) for p in D["paths"]]
        idx = None
        if args.subsample and sname in args.subsample_sets and len(paths) > args.subsample:
            idx = np.sort(np.random.default_rng(20261117).choice(len(paths), args.subsample, replace=False))
            paths = [paths[i] for i in idx]
        for view, frac in VIEWS.items():
            f = OUT / f"{sname}__{view}.npz"
            if f.exists():
                continue
            t0 = time.time()
            res = {m + s: [] for m in loaded for s in ("", "_flip")}
            with torch.no_grad():
                for xs in DataLoader(CropDs(paths, frac, tfs), batch_size=16, num_workers=args.workers):
                    for k, (mid, (fn, _, _)) in enumerate(loaded.items()):
                        res[mid].append(fn(xs[k].to(device)).float().cpu().numpy())
                        res[mid + "_flip"].append(fn(xs[2 + k].to(device)).float().cpu().numpy())
            arr = {k: np.concatenate(v) for k, v in res.items()}
            if idx is not None:
                arr["idx"] = idx
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, **arr)
            tmp.replace(f)
            print(f"{sname} {view}: {len(paths)} images, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
