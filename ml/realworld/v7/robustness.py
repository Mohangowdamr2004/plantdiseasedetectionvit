"""
robustness.py -- V7 photographic-robustness evaluation (NO training, NO new labels).

Question: how much do ViT-B/16 v3, MobileNetV2 v3 and their fusion lose when REAL photographs of the development test set are degraded the way a phone camera
degrades them (low light, glare, blur, JPEG, low resolution, distance, partial leaf, tilt, colour cast, sensor noise)?  The perturbations are SYNTHETIC: this measures
sensitivity, it is not a field-accuracy measurement and not new data.  Labels come from the existing development set (v3_dev_test, n = 2,263); the sealed set is never read.

Each condition is applied to the original-resolution photograph, then the normal inference pipeline (resize 224 -> normalise) runs.  Both models score the same pixels
(single full view, no flip), so the clean row is the paired reference.  Output: ml/reports/v7/robustness/logits_<condition>.npz (resumable: existing files are skipped).

    python -m ml.realworld.v7.robustness            # ~20-25 min on the GTX 1650; one GPU job only
"""
import argparse
import io
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.evaluation.evaluate_model import load_for_eval
from ml.realworld.extract import MODELS
from ml.realworld.v6.posthoc import load

OUT = PROJECT_ROOT / "ml" / "reports" / "v7" / "robustness"


def _blur(frac):
    return lambda im, r: im.filter(ImageFilter.GaussianBlur(radius=max(0.5, frac * min(im.size))))


def _jpeg(q):
    def f(im, r):
        b = io.BytesIO()
        im.save(b, "JPEG", quality=q)
        b.seek(0)
        return Image.open(b).convert("RGB")
    return f


def _lowres(px):
    def f(im, r):
        w, h = im.size
        s = px / min(w, h)
        if s >= 1:
            return im
        return im.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR)
    return f


def _noise(sigma):
    def f(im, r):
        a = np.asarray(im, dtype=np.float32)
        return Image.fromarray(np.clip(a + r.normal(0, sigma, a.shape), 0, 255).astype(np.uint8))
    return f


def _zoom_out(frac):                 # leaf appears smaller / further away: paste the photograph in the centre of a mean-colour canvas
    def f(im, r):
        w, h = im.size
        m = tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0))
        c = Image.new("RGB", (int(w / frac), int(h / frac)), m)
        c.paste(im, ((c.width - w) // 2, (c.height - h) // 2))
        return c
    return f


def _center_crop(frac):              # partial leaf visible
    def f(im, r):
        w, h = im.size
        cw, ch = int(w * frac), int(h * frac)
        l, t = (w - cw) // 2, (h - ch) // 2
        return im.crop((l, t, l + cw, t + ch))
    return f


def _rotate(deg):
    return lambda im, r: im.rotate(deg, resample=Image.BILINEAR, expand=False, fillcolor=(0, 0, 0))


def _tilt(strength):                 # mild perspective (camera not perpendicular to the leaf)
    def f(im, r):
        w, h = im.size
        d = strength * w
        coeffs = _perspective([(0, 0), (w, 0), (w, h), (0, h)], [(d, d * 0.5), (w - d, 0), (w, h), (0, h)])
        return im.transform(im.size, Image.PERSPECTIVE, coeffs, Image.BILINEAR, fillcolor=(0, 0, 0))
    return f


def _perspective(dst, src):
    A, B = [], []
    for (x, y), (X, Y) in zip(dst, src):
        A += [[x, y, 1, 0, 0, 0, -X * x, -X * y], [0, 0, 0, x, y, 1, -Y * x, -Y * y]]
        B += [X, Y]
    return np.linalg.solve(np.asarray(A, float), np.asarray(B, float)).tolist()


def _cast(rg, bg):
    def f(im, r):
        a = np.asarray(im, dtype=np.float32) * np.array([rg, 1.0, bg], dtype=np.float32)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return f


def _overexposed(gain):              # blown highlights / glare-like clipping
    def f(im, r):
        a = np.asarray(im, dtype=np.float32) * gain
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return f


CONDITIONS = {
    "clean": lambda im, r: im,
    "dark_0.5": lambda im, r: ImageEnhance.Brightness(im).enhance(0.5),
    "dark_0.3": lambda im, r: ImageEnhance.Brightness(im).enhance(0.3),
    "bright_1.5": lambda im, r: ImageEnhance.Brightness(im).enhance(1.5),
    "overexposed_x2": _overexposed(2.0),
    "low_contrast_0.5": lambda im, r: ImageEnhance.Contrast(im).enhance(0.5),
    "blur_light": _blur(0.006),
    "blur_strong": _blur(0.02),
    "jpeg_q15": _jpeg(15),
    "lowres_96": _lowres(96),
    "noise_s15": _noise(15),
    "zoom_out_0.6": _zoom_out(0.6),
    "crop_0.7": _center_crop(0.7),
    "crop_0.5": _center_crop(0.5),
    "rotate_30": _rotate(30),
    "tilt_0.12": _tilt(0.12),
    "warm_cast": _cast(1.2, 0.8),
    "cool_cast": _cast(0.85, 1.2),
}


class Perturbed(Dataset):
    def __init__(self, paths, cond, tfs):
        self.paths, self.tfs, self.cond = paths, tfs, cond   # condition looked up by name: lambdas cannot be pickled by Windows worker processes

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        rng = np.random.default_rng(1000 + i)      # deterministic noise
        img = CONDITIONS[self.cond](img, rng)
        return tuple(tf(img) for tf in self.tfs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="smoke test only (output is not written)")
    ap.add_argument("--vit-checkpoint", default=None, help="evaluate ONLY this ViT checkpoint directory (an experiment) instead of the two served models; needs --tag")
    ap.add_argument("--tag", default=None, help="experiment name: logits go to ml/reports/v7/robustness_exp/<tag>/")
    args = ap.parse_args()
    out_dir = OUT if not args.vit_checkpoint else OUT.parent / "robustness_exp" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    D = load("v3_dev_test")
    paths = [str(p) for p in D["paths"]]
    if args.limit:
        paths = paths[: args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = {}
    if args.vit_checkpoint:
        loaded["vit_rw_v3"] = load_for_eval("vit", PROJECT_ROOT / args.vit_checkpoint, device)       # stored under the served key so the analysis code is shared
        loaded["vit_rw_v3"][1].eval()
    else:
        for mid in ("vit_rw_v3", "mobilenetv2_rw_v3"):
            kind, ck = MODELS[mid]
            loaded[mid] = load_for_eval(kind, PROJECT_ROOT / ck, device)
            loaded[mid][1].eval()
    tfs = [T.Compose([T.Resize((i["image_size"], i["image_size"]), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize(i["mean"], i["std"])])
           for (_, _, i) in loaded.values()]
    for cond in args.conditions:
        f = out_dir / f"logits_{cond}.npz"
        if f.exists() and not args.limit:
            continue
        t0 = time.time()
        res = {m: [] for m in loaded}
        loader = DataLoader(Perturbed(paths, cond, tfs), batch_size=16, num_workers=args.workers)
        with torch.no_grad():
            for xs in loader:
                for (mid, (fn, _, _)), x in zip(loaded.items(), xs):
                    res[mid].append(fn(x.to(device)).float().cpu().numpy())
        arr = {m: np.concatenate(v) for m, v in res.items()}
        assert all(np.isfinite(v).all() for v in arr.values())
        if not args.limit:
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, **arr)
            tmp.replace(f)
        print(f"{cond:18s} {len(paths)} images {time.time() - t0:5.0f}s  free-VRAM-peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
