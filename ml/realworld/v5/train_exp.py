"""
train_exp.py -- controlled single-factor experiments on top of ml/realworld/train_v3.py (final run, 2026-11-16).

train_v3.main() is reused UNCHANGED (same partition file, same leakage guards, same field-val model selection, same outputs, versioned run directory); this wrapper only swaps one
factor per run by patching the module-level hooks train_v3 resolves at call time:

  --aug           default | light | strong | none        (training transforms; eval transforms never change)
  --class-weight  sqrt | none | inv                      (loss weights; baseline = sqrt-inverse-frequency)
  --sampler       sqrt | uniform | balanced              (WeightedRandomSampler; baseline = count^-0.5)
  --schedule      cosine | constant | linear | onecycle  (all with the same 6 % warm-up)
  --dropout P     (MobileNetV2 classifier dropout)

Everything else (--lr, --head-lr [= fine-tuning depth: backbone vs head], --weight-decay, --label-smoothing, --epochs, ...) is train_v3's own flag.
Training data come only from train_v3's own partition roles (its hard leakage assertions stay active).
"""
import math
import sys

import torch
import torch.nn as nn
import torchvision.transforms as T

import ml.realworld.train_v3 as TV3
from ml.realworld.train_rw import LowQuality, make_transforms as base_make_transforms

EXTRA = {"--aug": "default", "--class-weight": "sqrt", "--sampler": "sqrt", "--schedule": "cosine", "--dropout": None}


def pop_extra(argv):
    opts, out, i = dict(EXTRA), [], 0
    while i < len(argv):
        if argv[i] in EXTRA:
            opts[argv[i]] = argv[i + 1]
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return opts, out


def make_tf(aug):
    def f(size, mean, std):
        train, evalt = base_make_transforms(size, mean, std)
        inter = T.InterpolationMode.BILINEAR
        if aug == "light":
            train = T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0), interpolation=inter), T.RandomHorizontalFlip(),
                               T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15), T.ToTensor(), T.Normalize(mean, std)])
        elif aug == "none":
            train = T.Compose([T.Resize((size, size), interpolation=inter), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(mean, std)])
        elif aug == "strong":
            train = T.Compose([T.RandomResizedCrop(size, scale=(0.15, 1.0), ratio=(0.7, 1.43), interpolation=inter), T.RandomHorizontalFlip(), T.RandomVerticalFlip(p=0.3),
                               T.RandomRotation(45), T.TrivialAugmentWide(), T.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.45, hue=0.05), T.RandomGrayscale(0.05),
                               LowQuality(0.4), T.ToTensor(), T.Normalize(mean, std), T.RandomErasing(p=0.3, scale=(0.02, 0.15), value=0)])
        return train, evalt
    return f


def make_sched(kind):
    def f(opt, total, warm):
        def lam(s):
            if s < warm:
                return (s + 1) / max(1, warm)
            p = min(1.0, (s - warm) / max(1, total - warm))
            if kind == "constant":
                return 1.0
            if kind == "linear":
                return 1.0 - p
            if kind == "onecycle":      # warm-up then fast cosine to ~0 over the first 70 % and a flat floor
                return max(0.02, 0.5 * (1 + math.cos(math.pi * min(1.0, p / 0.7))))
            return 0.5 * (1 + math.cos(math.pi * p))
        return torch.optim.lr_scheduler.LambdaLR(opt, lam)
    return f


class NNShim:
    """torch.nn with a CrossEntropyLoss whose class weights follow --class-weight (train_v3 passes the sqrt-inverse-frequency vector)."""
    def __init__(self, mode):
        self.mode = mode

    def __getattr__(self, name):
        return getattr(nn, name)

    def CrossEntropyLoss(self, weight=None, **kw):      # noqa: N802
        if weight is not None and self.mode == "none":
            weight = None
        elif weight is not None and self.mode == "inv":
            w = weight.clone() ** 2
            weight = w / w.mean()
        return nn.CrossEntropyLoss(weight=weight, **kw)


def main():
    opts, rest = pop_extra(sys.argv[1:])
    sys.argv = [sys.argv[0]] + rest
    TV3.make_transforms = make_tf(opts["--aug"])
    TV3.cosine_with_warmup = make_sched(opts["--schedule"])
    TV3.nn = NNShim(opts["--class-weight"])
    sampler_mode = opts["--sampler"]
    base_sampler = TV3.WeightedRandomSampler

    def sampler(weights, num_samples, replacement, generator):
        w = torch.as_tensor(weights, dtype=torch.double)
        if sampler_mode == "uniform":
            w = torch.ones_like(w)
        elif sampler_mode == "balanced":
            w = w ** 2                      # train_v3 passes count^-0.5; squared = count^-1 (class-balanced)
        return base_sampler(w, num_samples=num_samples, replacement=replacement, generator=generator)
    TV3.WeightedRandomSampler = sampler
    if opts["--dropout"] is not None:
        orig_build = TV3.build_arch
        p = float(opts["--dropout"])

        def build(arch, nc, pretrained=False):
            model, meta = orig_build(arch, nc, pretrained=pretrained)
            for m in model.modules():
                if isinstance(m, nn.Dropout):
                    m.p = p
            return model, meta
        TV3.build_arch = build
    print("EXPERIMENT FACTORS:", opts, flush=True)
    TV3.main()


if __name__ == "__main__":
    main()
