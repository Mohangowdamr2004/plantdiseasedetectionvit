"""peek_bonly.py -- diagnostic contact sheet: B-only images next to their hash-nearest A image, grouped by hash distance (<=4, 5-8, >8). Writes a PNG under the scratchpad / given path only."""
import io
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from ml.mendeley.analyze import CACHE, load
from ml.mendeley.list_zip import ZIPS

out = sys.argv[1]
A, B = load("A"), load("B")
m = np.load(CACHE / "match_arrays.npz")
bo, d, ai = m["B_only_idx"], m["B_only_dist"], m["B_only_A_idx"]
zA, zB = zipfile.ZipFile(ZIPS["A_without_augmentation"]), zipfile.ZipFile(ZIPS["B_with_augmentation"])
rng = np.random.default_rng(0)
groups = {"hamming<=4": np.where(d <= 4)[0], "hamming 5-8": np.where((d > 4) & (d <= 8))[0], "hamming>8": np.where(d > 8)[0]}
tiles = []
for name, ids in groups.items():
    for j in rng.choice(ids, 5, replace=False):
        b = str(B["member"][bo[j]])
        a = str(A["member"][ai[j]])
        ib = Image.open(io.BytesIO(zB.read(b))).convert("RGB").resize((160, 160))
        ia = Image.open(io.BytesIO(zA.read(a))).convert("RGB").resize((160, 160))
        t = Image.new("RGB", (330, 190), "white")
        t.paste(ib, (0, 20)), t.paste(ia, (170, 20))
        dr = ImageDraw.Draw(t)
        dr.text((2, 2), f"{name} d={d[j]} | B-only {b.split('/')[1][:24]}", fill="black")
        dr.text((172, 182 - 12), "nearest A", fill="black")
        tiles.append(t)
W = 3
sheet = Image.new("RGB", (W * 330, ((len(tiles) + W - 1) // W) * 190), "white")
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % W) * 330, (i // W) * 190))
sheet.save(out)
print("saved", out)
