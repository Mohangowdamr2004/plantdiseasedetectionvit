"""
hash_pass.py -- Stage 1b/3a: decodes every image of the two Mendeley archives (straight from the ZIP, in memory) and of the existing project datasets, and records per image
  sha256 of the file bytes, byte size, width, height, mode, format, decode status,
  ahash / dhash / phash (64-bit, orientation as stored) and `phash_canon` = the smallest phash over the 8 rotations / mirror images (so a rotated or flipped copy hashes identically).
Nothing is extracted to disk and no source file is modified. Results: ml/mendeley/cache/<source>.npz

Sources: A (without augmentation ZIP), B (with augmentation ZIP), mp_dataset (MP_dataset/, 64,199 images), rw (ml/realworld/data manifest: the real-world photographs, resized copies).
    python -m ml.mendeley.hash_pass --sources A B mp_dataset rw --workers 3
"""
import argparse
import csv
import hashlib
import io
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

from ml.mendeley.list_zip import ZIPS
from ml.common.plantvillage_data import PROJECT_ROOT

CACHE = PROJECT_ROOT / "ml" / "mendeley" / "cache"
_ZF = {}


def _bits(b):
    return int(np.packbits(b.astype(np.uint8).ravel()).view(">u8")[0])


def hashes(img):
    g = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    out = []
    for k in range(4):
        for flip in (False, True):
            v = np.rot90(g, k)
            v = v[:, ::-1] if flip else v
            d = dctn(v, norm="ortho")[:8, :8]
            out.append(_bits(d > np.median(d)))
    ph = out[0]
    a8 = np.asarray(img.convert("L").resize((8, 8), Image.LANCZOS), dtype=np.float64)
    ah = _bits(a8 > a8.mean())
    d9 = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.float64)
    dh = _bits(d9[:, 1:] > d9[:, :-1])
    return ah, dh, ph, min(out)


def one(task):
    kind, loc, member = task
    try:
        if kind == "zip":
            zf = _ZF.get(loc)
            if zf is None:
                zf = _ZF[loc] = zipfile.ZipFile(loc)
            data = zf.read(member)
        else:
            data = Path(member).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        with Image.open(io.BytesIO(data)) as im:
            fmt, mode, (w, h) = im.format, im.mode, im.size
            im.load()
            rgb = im.convert("RGB")
        ah, dh, ph, pc = hashes(rgb)
        return (member, sha, len(data), w, h, mode, fmt or "", 1, ah, dh, ph, pc)
    except Exception as e:  # noqa: BLE001 - recorded as a corrupt / unreadable image, never skipped silently
        return (member, "", 0, 0, 0, "", f"ERR:{type(e).__name__}", 0, 0, 0, 0, 0)


def tasks_for(source):
    if source in ("A", "B"):
        key = "A_without_augmentation" if source == "A" else "B_with_augmentation"
        z = zipfile.ZipFile(ZIPS[key])
        return [("zip", str(ZIPS[key]), i.filename) for i in z.infolist() if not i.is_dir()]
    if source == "mp_dataset":
        return [("file", "", str(p)) for p in sorted((PROJECT_ROOT / "MP_dataset").rglob("*")) if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if source == "rw":
        rows = list(csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data/manifest.csv", encoding="utf-8")))
        return [("file", "", str(PROJECT_ROOT / r["path"])) for r in rows]
    raise KeyError(source)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["A", "B", "mp_dataset", "rw"])
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    for s in args.sources:
        out = CACHE / f"{s}.npz"
        if out.exists():
            print(s, "cached", flush=True)
            continue
        t0 = time.time()
        tasks = tasks_for(s)
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(one, tasks, chunksize=64))
        cols = list(zip(*res))
        np.savez(out, member=np.array(cols[0]), sha256=np.array(cols[1]), nbytes=np.array(cols[2], dtype=np.int64), width=np.array(cols[3], dtype=np.int32), height=np.array(cols[4], dtype=np.int32),
                 mode=np.array(cols[5]), fmt=np.array(cols[6]), ok=np.array(cols[7], dtype=np.uint8), ahash=np.array(cols[8], dtype=np.uint64), dhash=np.array(cols[9], dtype=np.uint64),
                 phash=np.array(cols[10], dtype=np.uint64), phash_canon=np.array(cols[11], dtype=np.uint64))
        print(f"{s}: {len(res)} images, {sum(1 for r in res if not r[7])} unreadable, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
