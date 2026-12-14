"""
figure_audit.py (Priority 3: data quality) -- finds images that are NOT photographs of a leaf: paper figures, multi-panel collages, charts, screenshots (found by eye in the gray-leaf-spot error montage).
Zero-shot CLIP (cached image embeddings) with fixed prompts; P(figure) = softmax mass of the figure prompts. Nothing is deleted or relabelled: a CSV of flagged paths is written and the counts per source /
class are reported; the precision of the flag is checked by eye on random samples (docs). Roles are those of the v3 partition (train / val / dev).
    python -m ml.realworld.v4.figure_audit
"""
import csv
import collections

import numpy as np
import torch

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.ood.plant_presence import CLIP_REPO, CLIP_REVISION
from ml.realworld.evaluate_models import CLASSES, meta

FIG = ["a scientific figure with several panels and text labels", "a collage of several different photographs", "a chart or diagram with text", "a screenshot of a document or web page",
       "an illustration or drawing with captions"]
PHOTO = ["a photo of a plant leaf", "a close-up photo of a leaf with disease spots", "a photo of a plant in a field", "a photo of a healthy green leaf"]
SETS = ["v3_train", "v3_val_model", "v3_val_policy", "v3_dev_test"]
OUT = PROJECT_ROOT / "ml" / "reports" / "realworld_v4"


def main():
    from transformers import CLIPModel, CLIPProcessor
    m = CLIPModel.from_pretrained(CLIP_REPO, revision=CLIP_REVISION, local_files_only=True).eval()
    pr = CLIPProcessor.from_pretrained(CLIP_REPO, revision=CLIP_REVISION, local_files_only=True)
    with torch.no_grad():
        t = m.get_text_features(**pr(text=FIG + PHOTO, return_tensors="pt", padding=True))
        t = (t / t.norm(dim=-1, keepdim=True)).numpy()
    scale = float(m.logit_scale.exp())
    rows = []
    for s in SETS:
        d = meta(s)
        z = scale * d["clip_emb"] @ t.T
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        pf = p[:, :len(FIG)].sum(1)
        for i in range(len(pf)):
            rows.append((s, str(d["paths"][i]), CLASSES[int(d["labels"][i])] if int(d["labels"][i]) >= 0 else "", str(d["dataset"][i]), float(pf[i])))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "figure_audit_scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "path", "label", "source", "p_figure"])
        w.writerows(rows)
    for thr in (0.5, 0.8, 0.9):
        c = collections.Counter((r[0]) for r in rows if r[4] >= thr)
        print(f"P(figure) >= {thr}:", dict(c), "of", dict(collections.Counter(r[0] for r in rows)))
    fl = [r for r in rows if r[4] >= 0.8 and r[0] != "v3_dev_test"]
    print("train+val flagged >= 0.8 by source:", collections.Counter(r[3] for r in fl).most_common())
    print("flagged >= 0.8 by class (all sets):", collections.Counter(r[2] for r in rows if r[4] >= 0.8).most_common(8))
    gls = [r for r in rows if r[2].endswith("Gray_leaf_spot")]
    print(f"gray leaf spot images {len(gls)}; flagged >= 0.8: {sum(r[4] >= 0.8 for r in gls)}; >= 0.5: {sum(r[4] >= 0.5 for r in gls)}")


if __name__ == "__main__":
    main()
