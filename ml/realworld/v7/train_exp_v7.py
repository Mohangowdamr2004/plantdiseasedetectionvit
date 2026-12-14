"""
train_exp_v7.py -- V7 experiment E5: targeted PHOTOGRAPHIC augmentation, motivated by the synthetic-degradation diagnosis (ml/reports/v7/robustness_table.md).

Diagnosis: the existing training augmentation (RandomResizedCrop scale 0.25-1, brightness +-40 %, 25 % mild blur) never shows a leaf SMALLER than the frame and never shows
strongly dark / blown-out exposure, and the served models lose 11 points when the photograph is zoomed out to 60 %, 9 points at x2 exposure, 5 points at 30 % brightness.
Hypothesis: adding exactly those two augmentations (zoom-out on a mean-colour canvas, p = 0.30, leaf 50-90 % of the frame; strong dark / bright exposure with clipping, p = 0.25)
recovers accuracy in those conditions without lowering clean accuracy.  Everything else is the V5 protocol unchanged (same init, same partition, same epochs, same lr), so the
comparison is with `exp_vit_c0_control` (the same extra epoch with the default augmentation).

    python -m ml.realworld.v7.train_exp_v7 --arch vit --init ml/vit/runs/vit_b16_rw_v3/best --epochs 1 --batch-size 4 --grad-accum 8 --patience 1 --workers 2 --val-workers 1 \
        --run-name exp_vit_v7_photoaug --lr 1e-5 --aug photo
"""
import random

import torchvision.transforms as T
from PIL import Image, ImageEnhance

import ml.realworld.v5.train_exp as TE
from ml.realworld.train_rw import make_transforms as base_make_transforms

_orig_make_tf = TE.make_tf


class ZoomOut:
    """The leaf appears smaller (the photographer is further away): the photograph is pasted into the centre of a mean-colour canvas so that it fills 50-90 % of the frame."""

    def __init__(self, p=0.30, lo=0.5, hi=0.9):
        self.p, self.lo, self.hi = p, lo, hi

    def __call__(self, img):
        if random.random() > self.p:
            return img
        f = random.uniform(self.lo, self.hi)
        w, h = img.size
        c = tuple(int(v) for v in img.resize((8, 8)).resize((1, 1)).getpixel((0, 0)))
        canvas = Image.new("RGB", (int(w / f), int(h / f)), c)
        canvas.paste(img, ((canvas.width - w) // 2, (canvas.height - h) // 2))
        return canvas


class Exposure:
    """Under- or over-exposure beyond the +-40 % of ColorJitter: gain 0.3-0.6 (dark) or 1.5-2.2 (bright, clipped highlights)."""

    def __init__(self, p=0.25):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        g = random.uniform(0.3, 0.6) if random.random() < 0.5 else random.uniform(1.5, 2.2)
        return ImageEnhance.Brightness(img).enhance(g)


def make_tf(aug):
    if aug != "photo":
        return _orig_make_tf(aug)

    def f(size, mean, std):
        train, evalt = base_make_transforms(size, mean, std)
        return T.Compose([ZoomOut(), Exposure()] + list(train.transforms)), evalt
    return f


if __name__ == "__main__":
    TE.make_tf = make_tf
    TE.main()
