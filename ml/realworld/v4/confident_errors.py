"""
confident_errors.py (Priority 3) -- are some development 'errors' really label errors? Lists v3_dev_test images where ViT v3 disagrees with the dataset label at calibrated confidence >= 0.90
(the model was never trained on these images), writes the list, and builds contact sheets of a seeded random sample for visual inspection (a plausibility check by the engineer, NOT expert labelling).
    python -m ml.realworld.v4.confident_errors --seed 5 --n 32
"""
import argparse
import csv
import json
import random

import numpy as np
from PIL import Image, ImageDraw

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.v3 import evaluate_v3 as E

OUT = PROJECT_ROOT / "ml" / "reports" / "realworld_v4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    pol = json.load(open(E.REP / "policy_vit_v3.json"))
    d = E.load("v3_dev_test", pol["models"], pol["view"])
    P, conf, pred, st = E.states(d, pol["temperatures"], pol["tau"])
    y = d["y"]
    ce = [i for i in range(len(y)) if pred[i] != y[i] and conf[i] >= 0.90]
    print(f"dev_test n={len(y)}; errors {int((pred != y).sum())}; confident (>=0.90) errors {len(ce)}; of all confident predictions {int((conf >= 0.90).sum())}")
    with open(OUT / "confident_errors_dev_test_vit_v3.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "source", "dataset_label", "model_label", "confidence"])
        for i in ce:
            w.writerow([d["paths"][i], d["dataset"][i], E.CLASSES[y[i]], E.CLASSES[pred[i]], f"{conf[i]:.3f}"])
    random.Random(a.seed).shuffle(ce)
    sel = ce[:a.n]
    W = 260
    for part in range(0, len(sel), 16):
        chunk = sel[part:part + 16]
        cv = Image.new("RGB", (W * 4, (W + 30) * 4), "white")
        dr = ImageDraw.Draw(cv)
        for k, i in enumerate(chunk):
            im = Image.open(d["paths"][i]).convert("RGB")
            im.thumbnail((W, W))
            x, yy = (k % 4) * W, (k // 4) * (W + 30)
            cv.paste(im, (x, yy + 30))
            dr.text((x + 2, yy + 1), f"#{part + k + 1} {d['dataset'][i][:10]}", fill="black")
            dr.text((x + 2, yy + 10), f"DS: {E.CLASSES[y[i]].replace('___', ' / ')[:38]}", fill="blue")
            dr.text((x + 2, yy + 19), f"M : {E.CLASSES[pred[i]].replace('___', ' / ')[:38]} {conf[i]:.2f}", fill="red")
        cv.save(OUT / f"_confident_errors_sheet{part // 16 + 1}.jpg", quality=88)
    print("sheets written", (len(sel) + 15) // 16)


if __name__ == "__main__":
    main()
