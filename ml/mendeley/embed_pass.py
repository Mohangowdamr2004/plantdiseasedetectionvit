"""
embed_pass.py -- Stage 3b: CLIP ViT-B/32 image embeddings (the project's existing, unmodified CLIP) of every image needed for the candidate search of the duplicate / augmentation
audit: archive A, the B-only files (B images whose bytes are not in A), MP_dataset, and every image of ml/realworld/data/manifest.csv. Read-only; results in ml/mendeley/cache/emb_<source>.npy
    python -m ml.mendeley.embed_pass
"""
import csv
import io
import time
import zipfile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.mendeley.hash_pass import CACHE, ZIPS, tasks_for
from ml.ood.plant_presence import PlantPresenceDetector

TF = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])
_Z = {}


class DS(Dataset):
    def __init__(self, tasks):
        self.tasks = tasks

    def __len__(self):
        return len(self.tasks)

    def __getitem__(self, i):
        kind, loc, member = self.tasks[i]
        try:
            if kind == "zip":
                z = _Z.get(loc) or _Z.setdefault(loc, zipfile.ZipFile(loc))
                im = Image.open(io.BytesIO(z.read(member)))
            else:
                im = Image.open(member)
            return TF(im.convert("RGB")), 1
        except Exception:  # noqa: BLE001
            return torch.zeros(3, 224, 224), 0


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det = PlantPresenceDetector(dev)
    m = np.load(CACHE / "match_arrays.npz")
    bonly = tasks_for("B")
    bonly = [bonly[i] for i in m["B_only_idx"]]
    jobs = {"A": tasks_for("A"), "Bonly": bonly, "mp_dataset": tasks_for("mp_dataset"), "rw": tasks_for("rw")}
    for name, tasks in jobs.items():
        out = CACHE / f"emb_{name}.npy"
        if out.exists():
            print(name, "cached", flush=True)
            continue
        t0 = time.time()
        loader = DataLoader(DS(tasks), batch_size=128, num_workers=3, pin_memory=True)
        embs, oks = [], []
        with torch.no_grad():
            for x, ok in loader:
                f = det.model.get_image_features(pixel_values=x.to(dev))
                embs.append((f / f.norm(dim=-1, keepdim=True)).float().cpu().numpy())
                oks.append(ok.numpy())
        e = np.concatenate(embs).astype(np.float16)
        np.save(out, e)
        print(f"{name}: {len(e)} embeddings, {int((np.concatenate(oks) == 0).sum())} unreadable, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
