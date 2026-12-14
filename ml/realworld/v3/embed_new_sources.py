"""
embed_new_sources.py (Stage E prerequisite)
-------------------------------------------
CLIP ViT-B/32 embeddings (the project's unmodified, existing CLIP; identical preprocessing to ml/mendeley/embed_pass.py so they are comparable with the cached embeddings
of the real-world data, Mendeley A and MP_dataset) of every ingested new-source image, in the row order of ml/realworld/data_v3/new_sources_manifest.csv.
Also stores the zero-shot plant-presence probability of each image (used only to flag non-plant photographs for review, never as a label).
Output: ml/mendeley/cache/emb_new_sources.npy (float16, N x 512) and ml/realworld/data_v3/new_sources_plant_prob.npy.
    python -m ml.realworld.v3.embed_new_sources
"""
import csv
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.mendeley.embed_pass import TF
from ml.mendeley.hash_pass import CACHE
from ml.ood.plant_presence import PlantPresenceDetector, group_scores

MANIFEST = PROJECT_ROOT / "ml" / "realworld" / "data_v3" / "new_sources_manifest.csv"


class DS(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        try:
            with Image.open(PROJECT_ROOT / self.rows[i]["path"]) as im:
                return TF(im.convert("RGB")), 1
        except Exception:  # noqa: BLE001
            return torch.zeros(3, 224, 224), 0


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det = PlantPresenceDetector(dev)
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    t0 = time.time()
    embs, probs, oks = [], [], []
    with torch.no_grad():
        for x, ok in DataLoader(DS(rows), batch_size=64, num_workers=3, pin_memory=True):
            f = det.model.get_image_features(pixel_values=x.to(dev))
            f = (f / f.norm(dim=-1, keepdim=True)).float()
            pr = torch.softmax(det.scale * f @ det.text.T, dim=1).cpu().numpy()
            embs.append(f.cpu().numpy())
            probs.append(pr)
            oks.append(ok.numpy())
    e = np.concatenate(embs).astype(np.float16)
    pp = np.concatenate([group_scores(p)["plant"] for p in probs]).astype(np.float32)
    np.save(CACHE / "emb_new_sources.npy", e)
    np.save(MANIFEST.parent / "new_sources_plant_prob.npy", pp)
    print(f"{len(e)} embeddings, {int((np.concatenate(oks) == 0).sum())} unreadable, plant_prob<0.5: {int((pp < 0.5).sum())}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
