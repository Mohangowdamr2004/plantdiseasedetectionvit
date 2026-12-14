"""
stageA_supplement.py -- SUPPLEMENTARY re-reading of the historical test results after the Stage A correction. The historical numbers (docs/REALWORLD_MODEL_COMPARISON.md, 2,345 images) are NOT replaced;
this adds, from the same cached model outputs (plain full-image prediction):
  (a) accuracy on the historical test roster, (b) on the corrected roster (the 82 images whose domain is controlled / uncertain removed), (c) on the removed images alone,
  (d) the two classes whose field support the correction removed, per model.
    python -m ml.realworld.v3.stageA_supplement
"""
import csv
import json

import numpy as np

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld import metrics as M
from ml.realworld.evaluate_models import CLASSES, feats, meta

REP = PROJECT_ROOT / "ml" / "reports" / "realworld_v3"
MODELS = ["vit_v1", "vit_rw_v2", "mobilenetv2_v1", "mobilenetv2_rw_v2", "cnn_v1", "cnn_rw_v2"]


def main():
    mt = meta("rw_test")
    y = mt["labels"].astype(int)
    paths = [str(p).replace("\\", "/").replace(str(PROJECT_ROOT).replace("\\", "/") + "/", "") for p in mt["paths"]]
    corr = {r["path"]: r for r in csv.DictReader(open(PROJECT_ROOT / "ml/realworld/data_v3/splits_corrected.csv", encoding="utf-8"))}
    removed = np.array([corr[p]["corrected_split"] != "test" for p in paths])
    ext = np.array([corr[p]["dataset"] == "plantdoc_extended" for p in paths])
    out = {"n_historical": int(len(y)), "n_corrected": int((~removed).sum()), "n_removed": int(removed.sum()), "n_removed_plantdoc_extended": int((removed & ext).sum()), "models": {}}
    sp = [CLASSES.index("Tomato___Spider_mites Two-spotted_spider_mite"), CLASSES.index("Tomato___Target_Spot")]
    for m in MODELS:
        pred = feats("rw_test", m)["logits"].argmax(1)
        ok = pred == y
        r = {"historical": M.rate(ok.sum(), len(y)), "corrected": M.rate(ok[~removed].sum(), int((~removed).sum())), "removed_images_only": M.rate(ok[removed].sum(), int(removed.sum())),
             "removed_plantdoc_extended_only": M.rate(ok[removed & ext].sum(), int((removed & ext).sum())), "two_classes_on_historical_test": {}}
        for c in sp:
            mm = y == c
            r["two_classes_on_historical_test"][CLASSES[c]] = M.rate(ok[mm].sum(), int(mm.sum()))
        out["models"][m] = r
        print(f"{m:20s} historical {100 * r['historical']['rate']:.1f}% ({r['historical']['n']}) | corrected {100 * r['corrected']['rate']:.1f}% ({r['corrected']['n']}) | removed {100 * r['removed_images_only']['rate']:.1f}% ({r['removed_images_only']['n']}) | extended {100 * r['removed_plantdoc_extended_only']['rate']:.1f}%")
    (REP / "stageA_supplement.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
