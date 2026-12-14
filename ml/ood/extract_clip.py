"""
extract_clip.py -- caches the CLIP prompt probabilities (plant_presence.py) for every evaluation image.
Reads the same image lists as extract_features.py (val / test / ood / field / extra; the train subset is not needed).

    python -m ml.ood.extract_clip
Writes ml/ood/features/clip/<set>.npz  (prompt_probs [N, n_prompts], paths)
"""

import time

import numpy as np
import torch
from PIL import Image

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping
from ml.ood.extract_features import FEATURES, build_sets
from ml.ood.plant_presence import PlantPresenceDetector


def main(batch=64):
    _, c2i = load_class_mapping()
    sets = build_sets(c2i)
    det = PlantPresenceDetector("cuda" if torch.cuda.is_available() else "cpu")
    out = FEATURES / "clip"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("val", "test", "ood", "field", "extra"):
        f = out / f"{name}.npz"
        if f.exists():
            print(name, "cached")
            continue
        paths = sets[name][0]
        t0, probs = time.time(), []
        for i in range(0, len(paths), batch):
            imgs = []
            for p in paths[i:i + batch]:
                with Image.open(p) as im:
                    imgs.append(im.convert("RGB"))
            probs.append(det.prompt_probs(imgs))
        np.savez(f, prompt_probs=np.concatenate(probs), paths=np.asarray(paths))
        print(f"clip {name}: {len(paths)} images, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
