"""
background.py -- Stage 5 measurement: how uniform is the BACKGROUND of an image?  For every image: the standard deviation of the grayscale values in the outer ring (outer 12 % of each side),
and the mean saturation of that ring.  A photograph taken on a plain tray / table (PlantVillage style) has a very small ring std; a photograph taken in a field, garden or on a hand has a large one.
The measure is calibrated against two reference sets whose provenance is known from the project: MP_dataset (PlantVillage-style, controlled) and ml/realworld/data (web / field photographs).
It does NOT prove provenance: a controlled photograph can have a textured table, and a field photograph a blurred background.
    python -m ml.mendeley.background
"""
import io
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ml.mendeley.hash_pass import CACHE, tasks_for

_Z = {}


def one(task):
    kind, loc, member = task
    try:
        if kind == "zip":
            z = _Z.get(loc) or _Z.setdefault(loc, zipfile.ZipFile(loc))
            im = Image.open(io.BytesIO(z.read(member)))
        else:
            im = Image.open(member)
        im = im.convert("RGB").resize((128, 128), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32)
        gray = a.mean(2)
        r = 15
        mask = np.ones((128, 128), bool)
        mask[r:-r, r:-r] = False
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32)
        return float(gray[mask].std()), float(hsv[..., 1][mask].mean()), float(gray[mask].mean())
    except Exception:  # noqa: BLE001
        return (np.nan, np.nan, np.nan)


def main():
    m = np.load(CACHE / "match_arrays.npz")
    jobs = {"A": tasks_for("A"), "mp_dataset": tasks_for("mp_dataset"), "rw": tasks_for("rw")}
    tB = tasks_for("B")
    jobs["Bonly"] = [tB[i] for i in m["B_only_idx"]]
    for name, tasks in jobs.items():
        out = CACHE / f"bg_{name}.npy"
        if out.exists():
            continue
        t0 = time.time()
        with ProcessPoolExecutor(3) as ex:
            r = np.array(list(ex.map(one, tasks, chunksize=128)), dtype=np.float32)
        np.save(out, r)
        print(name, len(r), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
