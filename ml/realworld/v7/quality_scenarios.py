"""
quality_scenarios.py -- V7: does the pre-analysis image-quality advice behave sensibly on camera-style degradations of REAL photographs?

For a fixed random sample (seed 20261117) of v3_dev_test photographs, every degradation of ml.realworld.v7.robustness is applied and the production QualityAdvisor is run
(the same code as POST /api/image/quality).  Per condition we report how often the advice BLOCKS (declines to predict), WARNS or only TIPS -- and, using the robustness logits of the
same images, the fused accuracy of the photographs that were / were not blocked, so a block can be judged by whether it removes photographs that really are classified worse.
Nothing here changes a threshold.  Writes ml/reports/v7/quality_scenarios.json.
    python -m ml.realworld.v7.quality_scenarios
"""
import json
from collections import Counter

import numpy as np
from PIL import Image
from scipy.special import log_softmax, softmax

from backend.services.quality_service import QualityAdvisor
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.v6.posthoc import CFG, MNV, TEMP, VIT, load
from ml.realworld.v7.robustness import CONDITIONS

N = 600
REP = PROJECT_ROOT / "ml" / "reports" / "v7"


def main():
    D = load("v3_dev_test")
    idx = np.sort(np.random.default_rng(20261117).choice(len(D["y"]), N, replace=False))
    adv = QualityAdvisor(json.load(open(PROJECT_ROOT / "backend/validation_artifacts/validation_config.json", encoding="utf-8")),
                         PROJECT_ROOT / "backend/validation_artifacts/quality_advisory_v6.json")
    W = CFG["fusion"]["weights"]
    out = {"sample": f"{N} random v3_dev_test photographs (seed 20261117); synthetic degradations; development data", "conditions": {}}
    for cond, fn in CONDITIONS.items():
        lf = REP / "robustness" / f"logits_{cond}.npz"
        fused = None
        if lf.exists():
            L = np.load(lf)
            fused = softmax(W[VIT] * log_softmax(L[VIT] / TEMP[VIT], 1) + W[MNV] * log_softmax(L[MNV] / TEMP[MNV], 1), 1).argmax(1)
        blocked, codes, ok_flags = [], Counter(), []
        for j, i in enumerate(idx):
            with Image.open(str(D["paths"][i])) as im:
                img = im.convert("RGB")
            img = fn(img, np.random.default_rng(1000 + int(i)))
            a = adv.analyse(img)
            blocked.append(bool(a["blocking"]))
            for it in a["blocking"] + a["warnings"] + a["tips"]:
                codes[f"{it['level']}:{it['code']}"] += 1
        blocked = np.array(blocked)
        row = {"blocked_share": round(float(blocked.mean()), 4), "advice_counts": dict(codes)}
        if fused is not None:
            correct = fused[idx] == D["y"][idx]
            row["accuracy_all"] = round(float(correct.mean()), 4)
            row["accuracy_blocked"] = round(float(correct[blocked].mean()), 4) if blocked.any() else None
            row["accuracy_not_blocked"] = round(float(correct[~blocked].mean()), 4) if (~blocked).any() else None
            row["n_blocked"] = int(blocked.sum())
        out["conditions"][cond] = row
        print(cond, row, flush=True)
    (REP / "quality_scenarios.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
