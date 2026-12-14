"""
compare_models.py
-----------------
Builds ml/reports/model_comparison.json (+ PNG charts) from the REAL evaluation outputs in
ml/reports/eval/<name>/metrics.json. A model without a completed (non-partial) evaluation is
listed under "unavailable" with the reason -- no placeholder numbers are ever generated.

    python -m ml.evaluation.compare_models
    python -m ml.evaluation.compare_models --vit vit_b16_v1 --mobilenetv2 mnv2_v1 --cnn cnn_v1 --reference legacy_vit=legacy_vit_eval
"""

import argparse
import json
from pathlib import Path

from ml.common.plantvillage_data import PROJECT_ROOT

EVAL_DIR = PROJECT_ROOT / "ml" / "reports" / "eval"
OUT_JSON = PROJECT_ROOT / "ml" / "reports" / "model_comparison.json"
LABELS = {"vit": "ViT-B/16", "mobilenetv2": "MobileNetV2", "cnn": "Custom CNN"}


def _rel(p):
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(p)


def _load(name):
    p = EVAL_DIR / name / "metrics.json"
    if not p.is_file():
        return None, f"no evaluation found at {_rel(p)}"
    m = json.load(open(p, encoding="utf-8"))
    if m.get("partial"):
        return None, "evaluation was a partial smoke test (--limit); not reportable"
    return m, None


def _row(key, label, m, role):
    t = m.get("training") or {}
    lat = m.get("latency_ms", {})
    return {
        "key": key, "label": label, "role": role, "eval_name": m["name"], "provenance": m.get("provenance"),
        "n_test_images": m["n_test_images"], "accuracy": m["accuracy"],
        "macro_precision": m["macro"]["precision"], "macro_recall": m["macro"]["recall"], "macro_f1": m["macro"]["f1"],
        "weighted_precision": m["weighted"]["precision"], "weighted_recall": m["weighted"]["recall"],
        "weighted_f1": m["weighted"]["f1"],
        "parameters": m["parameters"], "model_size_mb": m["model_size_mb"],
        "latency_gpu_ms": (lat.get("gpu_batch1") or {}).get("mean_ms"),
        "latency_cpu_ms": (lat.get("cpu_batch1") or {}).get("mean_ms"),
        "training_seconds": t.get("total_training_wall_clock_seconds"),
        "epochs_completed": t.get("epochs_completed"), "epochs_planned": t.get("epochs_planned"),
        "train_images": t.get("train_images"), "stop_reason": t.get("stop_reason"),
        "checkpoint": m["checkpoint"], "checkpoint_sha256": m["checkpoint_sha256"],
        "confusion_matrix_png": f"ml/reports/eval/{m['name']}/confusion_matrix.png",
        "top_confusions": m.get("top_confusions", [])[:5],
    }


def _charts(rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not rows:
        return []
    names = [r["label"] for r in rows]
    green = ["#2f7d32", "#6aa84f", "#a9c97d", "#8d9b86"][: len(rows)]
    made = []
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, key, title in ((ax[0], "accuracy", "Test accuracy"), (ax[1], "macro_f1", "Test macro F1")):
        vals = [r[key] for r in rows]
        a.bar(names, vals, color=green)
        a.set_ylim(max(0.0, min(vals) - 0.05), 1.0), a.set_title(title)
        for i, v in enumerate(vals):
            a.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout(), fig.savefig(out_dir / "comparison_accuracy.png", dpi=150), plt.close(fig)
    made.append("comparison_accuracy.png")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a, key, title in ((ax[0], "model_size_mb", "Model size (MB)"), (ax[1], "latency_cpu_ms", "CPU latency, batch 1 (ms)"),
                          (ax[2], "training_seconds", "Training time (min)")):
        vals = [(r[key] / 60 if key == "training_seconds" and r[key] else r[key]) or 0 for r in rows]
        a.bar(names, vals, color=green), a.set_title(title)
        for i, v in enumerate(vals):
            a.text(i, v, f"{v:.1f}" if v else "n/a", ha="center", va="bottom", fontsize=8)
    fig.tight_layout(), fig.savefig(out_dir / "comparison_cost.png", dpi=150), plt.close(fig)
    made.append("comparison_cost.png")
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vit", default="vit_b16_v1")
    ap.add_argument("--mobilenetv2", default="mnv2_v1")
    ap.add_argument("--cnn", default="cnn_v1")
    ap.add_argument("--reference", action="append", default=[],
                    help="extra evaluated models shown separately as references, KEY=EVAL_NAME (e.g. legacy_vit=legacy_vit_eval)")
    args = ap.parse_args()

    rows, unavailable = [], []
    for key, name in (("vit", args.vit), ("mobilenetv2", args.mobilenetv2), ("cnn", args.cnn)):
        m, why = _load(name)
        if m is None:
            unavailable.append({"key": key, "label": LABELS[key], "reason": why})
        else:
            rows.append(_row(key, LABELS[key], m, "trained_in_this_project"))
    references = []
    for spec in args.reference:
        key, name = spec.split("=", 1)
        m, why = _load(name)
        if m is None:
            unavailable.append({"key": key, "label": key, "reason": why})
        else:
            references.append(_row(key, key, m, "reference_not_trained_in_this_project"))

    out_dir = OUT_JSON.parent
    charts = _charts(rows, out_dir)
    doc = {"test_split": "ml/data/manifest.csv split=test (identical for every model)",
           "note": "All figures are measured by ml/evaluation/evaluate_model.py on the held-out test split.",
           "models": rows, "references": references, "unavailable": unavailable,
           "charts": [f"ml/reports/{c}" for c in charts]}
    json.dump(doc, open(OUT_JSON, "w", encoding="utf-8"), indent=2)
    print(f"wrote {_rel(OUT_JSON)}: {len(rows)} model(s) available, {len(unavailable)} unavailable")
    for u in unavailable:
        print(f"  UNAVAILABLE {u['label']}: {u['reason']}")


if __name__ == "__main__":
    main()
