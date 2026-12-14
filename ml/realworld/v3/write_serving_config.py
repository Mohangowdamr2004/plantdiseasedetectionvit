"""
write_serving_config.py (Phase 3 / 6)
-------------------------------------
Turns the measured v3 policy files (ml/reports/realworld_v3/policy_<tag>.json, written by evaluate_v3 --stage dev) into the serving configuration. Nothing is typed by hand.

  1. backend/validation_artifacts/validation_config.json   gets an entry per v3 model (method msp_calibrated: calibrated max-softmax, temperature + tau from the policy) so that the single-model endpoint
                                                           /api/disease/predict applies the SAME gate as the analysis endpoint. Existing entries are preserved; the original file is backed up once.
  2. backend/analysis_config_v3.json                        the 'v3' profile of AnalysisService (primary model, per-model temperatures, tau, plant threshold).
  3. backend/field_summary_v3.json                          the honest accuracy summary shown in the UI (development + locked results are filled from the evaluation reports that exist).

    python -m ml.realworld.v3.write_serving_config --primary vit_rw_v3 --tags vit_rw_v3:vit_v3 mobilenetv2_rw_v3:mnv2_v3 cnn_rw_v3:cnn_v3
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from ml.common.plantvillage_data import PROJECT_ROOT
from ml.realworld.extract import MODELS

REP = PROJECT_ROOT / "ml" / "reports" / "realworld_v3"
VAL = PROJECT_ROOT / "backend" / "validation_artifacts" / "validation_config.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--tags", nargs="+", required=True, help="model_id:tag pairs")
    args = ap.parse_args()
    pols = {}
    for pair in args.tags:
        mid, tag = pair.split(":")
        pols[mid] = json.load(open(REP / f"policy_{tag}.json", encoding="utf-8"))
        assert pols[mid]["models"] == [mid], f"{tag} is not a single-model policy for {mid}"
    backup = VAL.with_name("validation_config.pre_v3.json")
    if not backup.exists():
        shutil.copy2(VAL, backup)
    cfg = json.load(open(VAL, encoding="utf-8"))
    for mid, p in pols.items():
        kind, ck = MODELS[mid]
        f = PROJECT_ROOT / ck
        f = f / "model.safetensors" if f.is_dir() else f
        cfg["models"][mid] = {"method": "msp_calibrated", "temperature": p["temperatures"][0], "thresholds": {"ood": 0.0, "confidence": p["tau"]}, "checkpoint_sha256": sha(f),
                              "operating_point": (f"v3 policy '{p['tag']}': tau {p['tau']:.4f} = smallest calibrated confidence with precision >= {p['target_precision_on_val_policy']} on val_policy and "
                                                  f"<= {p['max_false_accept_unsup_dev']:.0%} / {p['max_false_accept_unrel_dev']:.0%} false acceptance on the unsupported / unrelated DEVELOPMENT halves; "
                                                  "no classifier-embedding domain detector is part of this rule"),
                              "artifact": None, "policy_file": f"ml/reports/realworld_v3/policy_{p['tag']}.json", "view": p["view"]}
    json.dump(cfg, open(VAL, "w", encoding="utf-8"), indent=2)
    prim = pols[args.primary]
    ac = {"created": prim["created"], "derived_by": "ml/realworld/v3/write_serving_config.py from measured policies", "profile": "v3", "models": list(pols), "feature_model": args.primary,
          "primary_model": args.primary, "view": prim["view"], "knn_k": 5, "embedding_space": "clip+vit",
          "domain": {"top_n": 5, "threshold": 0.0, "retention": 0.9}, "lab_like": {"top_n": 5, "threshold": 0.904336154460907},
          "verify_lab": {"min_agree": 3, "min_visual_share": 0.9, "min_confidence": 0.99}, "verify_field": {"min_agree": 3, "min_visual_share": 0.8, "min_confidence": 0.0, "enabled": False},
          "temperatures": {mid: p["temperatures"][0] for mid, p in pols.items()},
          "v3_policy": {"primary": args.primary, "tau": prim["tau"], "plant_prob_threshold": prim["plant_prob_threshold"], "partition_sha256": prim["partition_sha256"]},
          "model_accuracy": {}, "external_summary_file": "backend/field_summary_v3.json"}
    ac["visual_index"] = False            # the reference index is in the embedding space of the ORIGINAL ViT; see AnalysisService
    # ---- accuracy shown in the UI: DEVELOPMENT and LOCKED results kept apart, read from the evaluation reports ----
    names = {"vit_rw_v3": "ViT-B/16 (real-world v3)", "mobilenetv2_rw_v3": "MobileNetV2 (real-world v3)", "cnn_rw_v3": "Custom CNN (real-world v3)"}
    summ = {"available": True, "profile": "v3", "models": {}}
    for pair in args.tags:
        mid, tag = pair.split(":")
        dev = json.load(open(REP / f"eval_{tag}_dev.json", encoding="utf-8"))
        d = dev["v3_dev_test"]
        ac["model_accuracy"][mid] = {"value": d["classifier_accuracy"]["rate"], "n_images": d["n"], "split": "real-world development test set (not independent: it influenced development)",
                                     "meaning": "accuracy of this model on 2,263 real-world photographs of the datasets it was fine-tuned on; NOT the accuracy for this image"}
        entry = {"label": names.get(mid, mid), "development": {"n": d["n"], "accuracy": d["classifier_accuracy"], "macro_f1": d["macro_f1"], "confirmed_coverage": d["confirmed_coverage"],
                                                              "accuracy_among_confirmed": d["accuracy_among_confirmed"], "false_acceptance_unsupported_crops": dev["unsup_test"]["false_acceptance_confirmed"],
                                                              "false_acceptance_unrelated": dev["unrel_test"]["false_acceptance_confirmed"]}}
        lp = REP / f"eval_{tag}_locked.json"
        if lp.exists():
            lr = json.load(open(lp, encoding="utf-8"))["result"]
            ev = {c: v for c, v in lr["per_class"].items() if v["evaluated"]}
            k, n = sum(v["recall"]["k"] for v in ev.values()), sum(v["recall"]["n"] for v in ev.values())
            from ml.realworld.metrics import rate
            entry["locked"] = {"n_images": lr["n"], "classes_evaluated": sorted(ev), "n_classes_evaluated": len(ev), "n_classes_not_evaluated": 36 - len(ev),
                               "pooled_accuracy_evaluated_classes": rate(k, n), "confirmed_coverage": lr["confirmed_coverage"], "accuracy_among_confirmed": lr["accuracy_among_confirmed"],
                               "per_class_recall": {c: v["recall"] for c, v in ev.items()}, "by_tier": lr.get("by_tier")}
        summ["models"][mid] = entry
    pm = summ["models"][args.primary]
    f = lambda r: f"{100 * r['rate']:.1f}% (95% CI {100 * r['ci95'][0]:.1f}-{100 * r['ci95'][1]:.1f}%)"
    summ["headline"] = (f"{pm['label']}: on {pm['development']['n']:,} real-world development photographs {f(pm['development']['accuracy'])}; this set influenced development and is not independent. "
                        + (f"On the sealed locked test ({pm['locked']['n_classes_evaluated']} of 36 classes had enough independent images to be evaluated: all grape) pooled accuracy was {f(pm['locked']['pooled_accuracy_evaluated_classes'])}; "
                           f"the other {pm['locked']['n_classes_not_evaluated']} classes could not be evaluated. " if "locked" in pm else "")
                        + f"Only {f(pm['development']['confirmed_coverage'])} of development photographs reach CONFIRMED; {f(pm['development']['accuracy_among_confirmed'])} of those were correct.")
    summ["meaning"] = "development and locked results are different things and are reported separately; see docs/REALWORLD_V3_RESULTS.md"
    json.dump(summ, open(PROJECT_ROOT / "backend" / "field_summary_v3.json", "w", encoding="utf-8"), indent=2)
    json.dump(ac, open(PROJECT_ROOT / "backend" / "analysis_config_v3.json", "w", encoding="utf-8"), indent=2)
    print("wrote validation entries for", list(pols), "and backend/analysis_config_v3.json (primary", args.primary + ")")


if __name__ == "__main__":
    main()
