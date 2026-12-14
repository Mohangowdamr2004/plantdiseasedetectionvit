"""
analyze_e5.py -- V7 experiment E5 verdict.  ViT-B/16 + targeted photographic augmentation (exp_vit_v7_photoaug) versus its CONTROL (exp_vit_c0_control: the same extra epoch, default augmentation).

Adoption rule, declared BEFORE the robustness runs:
  (a) clean: ViT-alone accuracy on v3_dev_test and v3_val_policy (flip view) not lower than the control by more than 1.0 point;
  (b) targeted conditions (zoom_out_0.6, overexposed_x2, dark_0.3): accuracy gain over the control >= 3 points with a paired-bootstrap 95 % CI above 0 in at least two of the three;
  (c) untargeted conditions (blur_strong, crop_0.7, tilt_0.12, warm_cast, rotate_30): no loss larger than 1.0 point against the control.
Writes ml/reports/v7/e5_results.json (consumed by the deck / reports).
"""
import json
import re

import numpy as np

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.v6.posthoc import VIT, load

REP = PROJECT_ROOT / "ml" / "reports" / "v7"
rng = np.random.default_rng(20261117)
TARGET = ["zoom_out_0.6", "overexposed_x2", "dark_0.3"]
UNTARGET = ["blur_strong", "crop_0.7", "tilt_0.12", "warm_cast", "rotate_30"]


def dev(tag):
    out = {}
    for line in open(PROJECT_ROOT / "ml/reports/final_run/logs" / f"{tag}.eval.log", encoding="utf-8"):
        m = re.search(r"(dev_test|val_policy): n=\d+ full acc ([\d.]+) macroF1 ([\d.]+) \| flip acc ([\d.]+) macroF1 ([\d.]+)", line)
        if m:
            out[m.group(1)] = {"flip_acc": float(m.group(4)), "flip_f1": float(m.group(5))}
    return out


def main():
    y = load("v3_dev_test")["y"]
    new, ctl = "exp_vit_v7_photoaug", "exp_vit_c0_control"
    # the E5 eval log lives in ml/reports/v7/logs (queue 2), the control's in the final-run logs
    new_dev = {}
    for line in open(REP / "logs" / f"{new}.eval.log", encoding="utf-8"):
        m = re.search(r"(dev_test|val_policy): n=\d+ full acc ([\d.]+) macroF1 ([\d.]+) \| flip acc ([\d.]+) macroF1 ([\d.]+)", line)
        if m:
            new_dev[m.group(1)] = {"flip_acc": float(m.group(4)), "flip_f1": float(m.group(5))}
    ctl_dev = dev(ctl)
    res = {"clean_flip_view": {"new": new_dev, "control": ctl_dev}, "conditions": {}}
    for f in sorted((REP / "robustness_exp" / new).glob("logits_*.npz")):
        cond = f.stem.replace("logits_", "")
        g = REP / "robustness_exp" / ctl / f.name
        if not g.exists():
            continue
        cn, cc = (np.load(f)[VIT].argmax(1) == y).astype(float), (np.load(g)[VIT].argmax(1) == y).astype(float)
        idx = rng.integers(0, len(y), (2000, len(y)))
        d = (cn[idx] - cc[idx]).mean(1)
        res["conditions"][cond] = {"new": round(float(cn.mean()), 4), "control": round(float(cc.mean()), 4), "delta": round(float(cn.mean() - cc.mean()), 4),
                                   "ci95": [round(float(np.quantile(d, .025)), 4), round(float(np.quantile(d, .975)), 4)]}
    c = res["conditions"]
    a = all(new_dev[k]["flip_acc"] >= ctl_dev[k]["flip_acc"] - 0.01 for k in ("dev_test", "val_policy"))
    b = sum(1 for k in TARGET if k in c and c[k]["delta"] >= 0.03 and c[k]["ci95"][0] > 0) >= 2
    u = all(c[k]["delta"] >= -0.01 for k in UNTARGET if k in c)
    res["criteria"] = {"a_clean_no_loss": bool(a), "b_targeted_gain": bool(b), "c_untargeted_no_loss": bool(u)}
    res["adopted"] = bool(a and b and u)
    t = ", ".join(f"{k.replace('_', ' ')} {c[k]['delta'] * 100:+.1f}" for k in TARGET if k in c)
    res["summary"] = (f"vs its control: clean dev {new_dev['dev_test']['flip_acc'] * 100:.1f} vs {ctl_dev['dev_test']['flip_acc'] * 100:.1f} %, val {new_dev['val_policy']['flip_acc'] * 100:.1f} vs {ctl_dev['val_policy']['flip_acc'] * 100:.1f} %; "
                      f"targeted conditions (points): {t}.")
    res["decision"] = "Adopted." if res["adopted"] else "Not adopted: " + ("; ".join(k for k, v in {"clean loss": not a, "no targeted gain": not b, "untargeted loss": not u}.items() if v)) + "."
    (REP / "e5_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
