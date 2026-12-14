"""
sets.py -- the named image sets of the real-world study (single source of truth for every script).

  rw_train / rw_val_model / rw_val_policy / rw_test   supported real-world photographs, roles from ml/realworld/data/splits.csv (see assign_splits.py)
  unsup_dev / unsup_test    real-world photographs of crops / conditions OUTSIDE the 36 classes (must never be CONFIRMED as one of them); halves by MD5 parity of the
                            path, except PlantSeg images from its original `test` split which are always `unsup_test`
  unrel_dev / unrel_test    unrelated photographs (animals, buildings, flowers, soil ...) of ml/ood/collection (halves as defined there)
  pv_test                   the 9,645-image PlantVillage held-out test split (laboratory; evaluation only)
  pv_val                    3,000-image PlantVillage validation sample (laboratory; thresholds of the laboratory-like tier)
  pv_ref                    30 PlantVillage TRAIN photographs per class (laboratory references of the visual index)
"""
import csv
import hashlib
import random

from ml.common.plantvillage_data import PROJECT_ROOT, load_class_mapping, load_split

DATA = PROJECT_ROOT / "ml" / "realworld" / "data"
FEATURES = PROJECT_ROOT / "ml" / "realworld" / "features"
SET_NAMES = ["rw_train", "rw_val_model", "rw_val_policy", "rw_test", "unsup_dev", "unsup_test", "unrel_dev", "unrel_test", "pv_test", "pv_val", "pv_ref"]


def _abs(p):
    return str(PROJECT_ROOT / p)


V3_PARTITIONS = PROJECT_ROOT / "ml" / "realworld" / "data_v3" / "partitions_v3.csv"
LOCKED_DIR = PROJECT_ROOT / "ml" / "realworld" / "locked_eval"
V3_ROLES = ("train", "val_model", "val_policy", "dev_test", "locked_test")   # NOT in SET_NAMES: v3 sets are requested explicitly, the locked one only behind the gate below


def _v3_set(role, c2i):
    """Sets of the v3 partition file (ml/realworld/data_v3/partitions_v3.csv). `locked_test` is gated: it can only be read when ml/realworld/locked_eval/frozen.json exists (written by
    ml.realworld.v3.freeze after model, thresholds and policy are final) AND PLANTIFY_LOCKED_EVAL=1 is set; every read is appended to ml/realworld/locked_eval/access.log."""
    import os
    import time
    if role not in V3_ROLES:
        raise KeyError(role)
    if role == "locked_test":
        if not (LOCKED_DIR / "frozen.json").is_file() or os.environ.get("PLANTIFY_LOCKED_EVAL") != "1":
            raise PermissionError("locked_test is sealed: it needs ml/realworld/locked_eval/frozen.json and PLANTIFY_LOCKED_EVAL=1 (final evaluation only; never for tuning)")
        with open(LOCKED_DIR / "access.log", "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} locked_test opened by {os.path.basename(os.sys.argv[0])} {' '.join(os.sys.argv[1:])}\n")
    rows = [r for r in csv.DictReader(open(V3_PARTITIONS, encoding="utf-8")) if r["role"] == role]
    return {"paths": [_abs(r["path"]) for r in rows], "labels": [c2i[r["label"]] for r in rows], "dataset": [r["source"] for r in rows], "supported": [1] * len(rows)}


def get_set(name):
    """-> dict(paths=[...], labels=[class index or -1], dataset=[...], supported=[0/1])"""
    _, c2i = load_class_mapping()
    if name.startswith("v3_"):
        return _v3_set(name[3:], c2i)
    if name.startswith("rw_"):
        split = name[3:]
        rows = [r for r in csv.DictReader(open(DATA / "splits.csv", encoding="utf-8")) if r["split"] == split]
        return {"paths": [_abs(r["path"]) for r in rows], "labels": [c2i[r["label"]] for r in rows], "dataset": [r["dataset"] for r in rows], "supported": [1] * len(rows)}
    if name in ("unsup_dev", "unsup_test"):
        rows = [r for r in csv.DictReader(open(DATA / "manifest.csv", encoding="utf-8")) if r["supported"] == "0" and r["dataset"] != "plantdoc_extended"]
        sel = []
        for r in rows:
            h = int(hashlib.md5(r["path"].encode()).hexdigest(), 16) % 2
            test = (r["dataset"] == "plantseg" and r["origin_split"] == "test") or (r["dataset"] != "plantseg" and h == 1)
            if test == (name == "unsup_test"):
                sel.append(r)
        return {"paths": [_abs(r["path"]) for r in sel], "labels": [-1] * len(sel), "dataset": [r["dataset"] for r in sel], "supported": [0] * len(sel)}
    if name in ("unrel_dev", "unrel_test"):
        rows = [r for r in csv.DictReader(open(PROJECT_ROOT / "ml/ood/collection/manifest.csv", encoding="utf-8")) if r["half"] == name.split("_")[1]]
        return {"paths": [_abs(r["path"]) for r in rows], "labels": [-1] * len(rows), "dataset": ["unrelated"] * len(rows), "supported": [0] * len(rows)}
    if name == "pv_test":
        s, _ = load_split("test", allow_test=True)
    elif name == "pv_val":
        v, _ = load_split("val")
        s = random.Random(3).sample(v, 3000)
    elif name == "pv_ref":
        from ml.ood.extract_features import stratified_subset
        t, _ = load_split("train")
        s = stratified_subset(t, 36 * 30, seed=7)
    else:
        raise KeyError(name)
    return {"paths": [x.path for x in s], "labels": [x.label for x in s], "dataset": ["plantvillage"] * len(s), "supported": [1] * len(s)}
