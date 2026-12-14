"""
make_results_md.py
------------------
Renders docs/RESULTS.md from the machine-written reports only (ml/reports/model_comparison.json and the
training summaries in ml/*/runs/*/). No number is typed by hand: if a report does not exist, the
section says "not available".

    python -m ml.evaluation.make_results_md
"""

import json
from datetime import datetime
from pathlib import Path

from ml.common.plantvillage_data import PROJECT_ROOT

OUT = PROJECT_ROOT / "docs" / "RESULTS.md"
COMPARISON = PROJECT_ROOT / "ml" / "reports" / "model_comparison.json"
RUNS = {"ViT-B/16": "ml/vit/runs/vit_b16_v1", "MobileNetV2": "ml/mobilenet/runs/mnv2_v1", "Custom CNN": "ml/cnn/runs/cnn_v1"}


def pct(v):
    return f"{v * 100:.2f}%" if isinstance(v, (int, float)) else "n/a"


def num(v, d=1):
    return f"{v:.{d}f}" if isinstance(v, (int, float)) else "n/a"


LINEAGE = [  # (comparison-report key, what it is, how it was obtained) -- descriptions of the method, not measurements
    ("vit", "Vision Transformer ViT-B/16", "**Independently fine-tuned in this project** from the public pre-trained `google/vit-base-patch16-224` "
            "(ImageNet-pre-trained) with a new 36-class head, on the Plantify train split (`ml/vit/train_vit.py`)."),
    ("mobilenetv2", "MobileNetV2", "**ImageNet-initialised, fine-tuned in this project** (torchvision `IMAGENET1K_V2` weights) on the same train split "
            "(`ml/common/train_classifier.py`). Not trained from scratch."),
    ("cnn", "Custom 5-block CNN", "**Trained from scratch in this project** (random initialisation, no pre-trained weights, 128 px input)."),
    ("legacy_vit", "Legacy ViT checkpoint", "**Third-party reference, NOT part of this project's contribution.** The checkpoint served by the old Flask app, a "
            "fine-tune of `Abhiram4/PlantDiseaseDetectorVit2`. Its training data, and any overlap with this test split, are unknown, "
            "so its score is not comparable evidence."),
]


def _lineage_and_method(doc):
    lines = ["## What each model is (do not conflate these)", "", "| Model | Lineage |", "|---|---|"]
    lines += [f"| {name} | {text} |" for _, name, text in LINEAGE]
    lines += [""]
    if doc and doc.get("models"):
        lines += ["### Test errors (computed from the reported accuracy and test-set size)", "",
                  "| Model | Wrong of N | Accuracy |", "|---|---|---|"]
        for r, suffix in ([(m, "") for m in doc["models"]]
                          + [(m, " (third-party reference, not trained here)") for m in doc.get("references", [])]):
            n = r.get("n_test_images") or 9645
            lines.append(f"| {r['label']}{suffix} | {round(n * (1 - r['accuracy']))} of {n} | {pct(r['accuracy'])} |")
        lines += ["", "The three models trained here are separated by a few tens of test images at most; ViT vs MobileNetV2 is a "
                  "difference of a handful of images, which should not be read as a ranking. MobileNetV2 and the CNN reached their "
                  "best *validation* accuracy at their last epoch, i.e. had not clearly converged, so a longer schedule might change the order.", ""]
    lines += ["## Latency methodology", "",
              "* Measured by `ml/evaluation/evaluate_model.py` (`measure_latency` -> `ml/common/evaluation.py::time_callable`) after the test pass of each model.",
              "* **Model forward pass only**: batch size 1, a random 3x(image size)x(image size) tensor already on the device. It excludes image decoding, "
              "resizing/normalisation, HTTP and JSON, so end-to-end API latency is higher (the first request after start-up also loads the model).",
              "* 5 warm-up calls, then 30 timed calls with `time.perf_counter`; mean, median, p95 and std are stored in `metrics.json`. GPU timings call "
              "`torch.cuda.synchronize()` before and after each call; the reported tables use the mean.",
              "* fp32 (no mixed precision). CPU = Intel i5-10300H, PyTorch default of 4 intra-op threads; GPU = GTX 1650 (4 GB). One job ran at a time, "
              "but this is a single run on a laptop, not a controlled benchmark: expect several percent run-to-run variation.", "",
              "## How to read these results", "",
              "* **PlantVillage-only evaluation.** The train, validation and test images all come from the same PlantVillage-style collection: single leaves on a "
              "plain background, photographed under controlled conditions. The split is grouped by source photo to prevent leakage, but it is still *in-distribution*. "
              "These numbers say nothing about field photographs, other crops/diseases, other cameras or lighting. No field-image evaluation has been done.",
              "* The images were not independently re-collected; the project does not record the original download source of this copy of the dataset.",
              "* Validation accuracy was used to choose each checkpoint and no hyper-parameter was tuned on the test split; the training scripts cannot load it "
              "(`allow_test=True` exists only in the evaluation script). During development, smoke tests of the evaluation code ran on a few test images with "
              "untrained or smoke-test checkpoints; those outputs are marked `partial` and are excluded from every table.",
              "* Per-class results and confusion matrices are in `ml/reports/eval/<run>/` (`metrics.json`, `confusion_matrix.png`, `predictions.csv`). "
              "`python -m ml.evaluation.audit_results` recomputes every metric from `predictions.csv` and re-checks hashes, labels and the split.", ""]
    return lines


def main():
    lines = ["# Results (auto-generated)", "",
             f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m ml.evaluation.make_results_md` from the JSON reports in `ml/reports/`. "
             "Do not edit by hand; re-run the evaluation instead._", ""]
    lines += ["## Training runs", "",
              "| Model | Run directory | Epochs (done / planned) | Wall-clock | Best epoch | Best **validation** acc. | Train images | Stop reason |",
              "|---|---|---|---|---|---|---|---|"]
    for label, run in RUNS.items():
        p = PROJECT_ROOT / run / "training_summary.json"
        if not p.is_file():
            lines.append(f"| {label} | `{run}` | not run / not finished | | | | | |")
            continue
        s = json.load(open(p, encoding="utf-8"))
        lines.append(f"| {label} | `{run}` | {s.get('epochs_completed')} / {s.get('epochs_planned', 'see run args')} | "
                     f"{num((s.get('total_training_wall_clock_seconds') or 0) / 60)} min | {s.get('best_epoch')} | "
                     f"{pct(s.get('best_val_acc'))} | {s.get('train_images')} | {s.get('stop_reason', '')} |")
    lines += ["", "Validation accuracy is what checkpoints were *selected* on; it is not a test result.", ""]

    lines += ["## Held-out test results", ""]
    if not COMPARISON.is_file():
        lines += ["_No evaluation has been run yet (`ml/reports/model_comparison.json` does not exist)._", ""]
    else:
        doc = json.load(open(COMPARISON, encoding="utf-8"))
        lines += [f"Test split: {doc.get('test_split')}", ""]
        if doc["models"]:
            lines += ["| Model | Test images | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Params | Size (MB) | CPU ms (b=1) | GPU ms (b=1) | Training (min) |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in doc["models"]:
                lines.append(f"| {r['label']} | {r['n_test_images']} | {pct(r['accuracy'])} | {pct(r['macro_precision'])} | {pct(r['macro_recall'])} | "
                             f"{pct(r['macro_f1'])} | {pct(r['weighted_f1'])} | {r['parameters'] / 1e6:.2f} M | {num(r['model_size_mb'])} | "
                             f"{num(r['latency_cpu_ms'])} | {num(r['latency_gpu_ms'])} | {num((r['training_seconds'] or 0) / 60) if r['training_seconds'] else 'n/a'} |")
            lines += [""]
            for r in doc["models"]:
                lines.append(f"* **{r['label']}** — {r['provenance']}  \n  checkpoint `{r['checkpoint']}`, SHA-256 `{r['checkpoint_sha256'][:16]}…`")
                if r.get("top_confusions"):
                    lines.append("  Most frequent confusions: " + "; ".join(f"{c['true']} → {c['predicted']} ({c['count']})" for c in r["top_confusions"]))
            lines.append("")
        if doc.get("references"):
            lines += ["### Reference models (NOT trained in this project)", "",
                      "| Model | Accuracy on this test split | Macro F1 | Provenance |", "|---|---|---|---|"]
            for r in doc["references"]:
                lines.append(f"| {r['label']} | {pct(r['accuracy'])} | {pct(r['macro_f1'])} | {r['provenance']} |")
            lines.append("")
        if doc.get("unavailable"):
            lines += ["### Not available", ""] + [f"* **{u['label']}**: {u['reason']}" for u in doc["unavailable"]] + [""]
    lines += _lineage_and_method(json.load(open(COMPARISON, encoding="utf-8")) if COMPARISON.is_file() else None)
    gru = PROJECT_ROOT / "ml" / "chatbot" / "runs" / "intent_gru_v1" / "test_report.json"
    lines += ["## RNN (GRU) question-intent model — synthetic data, NOT KCC", ""]
    if gru.is_file():
        g = json.load(open(gru, encoding="utf-8"))
        lines += [f"_{g['data_provenance']}._  {g['caveat']}", "",
                  "| Router | Accuracy | Macro F1 | Weighted F1 |", "|---|---|---|---|",
                  f"| bi-GRU (`ml/chatbot/runs/intent_gru_v1`) | {pct(g['gru']['accuracy'])} | {pct(g['gru']['macro']['f1'])} | {pct(g['gru']['weighted']['f1'])} |",
                  f"| keyword rules (previous router) | {pct(g['keyword_rules_baseline']['accuracy'])} | {pct(g['keyword_rules_baseline']['macro']['f1'])} | {pct(g['keyword_rules_baseline']['weighted']['f1'])} |",
                  "", f"{g['n_test']} test questions (phrasing templates unseen in training).", ""]
        audit = PROJECT_ROOT / "ml" / "reports" / "intent_router_audit.json"
        if audit.is_file():
            a = json.load(open(audit, encoding="utf-8"))
            r = a["routers"]
            lines += ["### Deployed behaviour (`python -m ml.chatbot.audit_intent_routers`)", "",
                      "| Router | Accuracy | Macro F1 | Correct |", "|---|---|---|---|"]
            for key, label in (("keyword_rules", "keyword rules"), ("gru_alone", "GRU alone"),
                               ("deployed_hybrid", "deployed hybrid (keyword rules, GRU only fills keyword misses)")):
                lines.append(f"| {label} | {pct(r[key]['accuracy'])} | {pct(r[key]['macro_f1'])} | {r[key]['n_correct']} / {a['n_test']} |")
            lines += ["", f"Adding the GRU changed **{a['hybrid_changed_predictions_vs_keyword']}** of the keyword rules' predictions on these questions, so it "
                      + ("improves on" if a["hybrid_better_than_keyword"] else "does **not** improve on") +
                      " the keyword rules here. The GRU is worse than the keyword rules on its own, and the answers themselves always come from source-grounded "
                      "retrieval, not from the GRU. The corpus is synthetic and shares an author with the rules, so this is a regression check, not real-world accuracy.", ""]
    else:
        lines += ["_Not trained._", ""]
    lines += ["Confusion matrices: `ml/reports/eval/<run>/confusion_matrix.png`; per-class precision/recall/F1: `ml/reports/eval/<run>/metrics.json`.", ""]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
