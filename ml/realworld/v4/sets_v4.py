"""
sets_v4.py -- named image sets introduced in the v4 pass. Kept OUT of ml/realworld/sets.py on purpose: that file is part of the frozen final-evaluation code (its hash is recorded in the freeze record) and must stay byte-identical.

  v4_unsupcrop_dev / v4_unsupcrop_test   independent UNSUPPORTED-CROP photographs (PlantSeg host plants outside the 14 supported crops; never used for training or tuning), split by CROP
                                          (ml/realworld/v4/build_unsup_crop_set.py). `dev` may be used to fit a crop gate; `test` is for evaluation of the fitted gate.

get_set() here handles the v4 names and delegates every other name (including the gated locked set) unchanged to ml.realworld.sets.get_set.
"""
import csv

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.sets import _abs
from ml.realworld.sets import get_set as _get_set_v3

V4_SET_NAMES = ["v4_unsupcrop_dev", "v4_unsupcrop_test"]
UNSUP_CROP_MANIFEST = PROJECT_ROOT / "ml" / "realworld" / "data_v4" / "unsup_crop_manifest.csv"


def get_set(name):
    if name in V4_SET_NAMES:
        rows = [r for r in csv.DictReader(open(UNSUP_CROP_MANIFEST, encoding="utf-8")) if r["half"] == name.split("_")[-1]]
        return {"paths": [_abs(r["path"]) for r in rows], "labels": [-1] * len(rows), "dataset": ["plantseg_other_crop:" + r["crop"] for r in rows], "supported": [0] * len(rows)}
    return _get_set_v3(name)
