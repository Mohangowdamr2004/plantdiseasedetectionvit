"""
audit_results.py
----------------
Independent release audit of the experiment outputs. For every evaluated model it checks:
  1. the evaluation covered the FULL test split, and every model saw the identical list of test images
  2. all metrics in metrics.json are recomputed from predictions.csv (own scikit-learn calls, not the stored numbers)
  3. the checkpoint file/dir SHA-256 matches the hash recorded at evaluation time
  4. training logs: epochs completed vs planned, best epoch, `test_split_used == false`
  5. no training log mentions the test split; the training scripts never request the test split
Writes ml/reports/audit_report.json and prints PASS/FAIL lines. Exit code 1 if any check fails.

    python -m ml.evaluation.audit_results
"""

import csv
import hashlib
import json
import re
import sys

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from ml.common.plantvillage_data import PROJECT_ROOT, load_split

EVAL = PROJECT_ROOT / "ml" / "reports" / "eval"
RUNS = {"vit_b16_v1": "ml/vit/runs/vit_b16_v1", "mnv2_v1": "ml/mobilenet/runs/mnv2_v1", "cnn_v1": "ml/cnn/runs/cnn_v1"}
results, failed = {}, []


def check(name, ok, detail=""):
    results[name] = {"passed": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + (f"  -- {detail}" if detail else ""))
    if not ok:
        failed.append(name)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main():
    test_samples, classes = load_split("test", allow_test=True)
    expected_paths = [s.rel for s in test_samples]
    expected_hash = hashlib.sha256("\n".join(expected_paths).encode()).hexdigest()
    check("test_split_size", len(expected_paths) == 9645, f"{len(expected_paths)} images in the manifest test split")

    trainval = {s.rel for s in load_split("train")[0]} | {s.rel for s in load_split("val")[0]}
    check("train_val_test_disjoint", not (trainval & set(expected_paths)))

    names = sorted(p.name for p in EVAL.iterdir() if (p / "metrics.json").is_file()) if EVAL.is_dir() else []
    for name in names:
        m = json.load(open(EVAL / name / "metrics.json", encoding="utf-8"))
        if m.get("partial"):
            check(f"{name}:not_partial", False, "partial smoke evaluation present in the eval directory")
            continue
        pred_file = EVAL / name / "predictions.csv"
        check(f"{name}:predictions_saved", pred_file.is_file())
        if not pred_file.is_file():
            continue
        rows = list(csv.DictReader(open(pred_file, encoding="utf-8")))
        check(f"{name}:same_test_set", [r["path"] for r in rows] == expected_paths and m.get("test_paths_sha256") == expected_hash,
              f"{len(rows)} predictions, identical order/content to the manifest test split")
        y = np.array([int(r["true_index"]) for r in rows])
        p = np.array([int(r["pred_index"]) for r in rows])
        check(f"{name}:labels_match_manifest", [s.label for s in test_samples] == y.tolist())
        labels = list(range(len(classes)))
        pm, rm, fm, _ = precision_recall_fscore_support(y, p, labels=labels, average="macro", zero_division=0)
        _, _, fw, _ = precision_recall_fscore_support(y, p, labels=labels, average="weighted", zero_division=0)
        got = {"accuracy": accuracy_score(y, p), "macro_p": pm, "macro_r": rm, "macro_f1": fm, "weighted_f1": fw}
        stored = {"accuracy": m["accuracy"], "macro_p": m["macro"]["precision"], "macro_r": m["macro"]["recall"],
                  "macro_f1": m["macro"]["f1"], "weighted_f1": m["weighted"]["f1"]}
        diff = max(abs(got[k] - stored[k]) for k in got)
        check(f"{name}:metrics_recomputed_from_predictions", diff < 1e-9,
              f"max abs diff {diff:.1e}; " + ", ".join(f"{k}={v:.4f}" for k, v in got.items()))
        cm = np.zeros((len(classes), len(classes)), int)
        for a, b in zip(y, p):
            cm[a, b] += 1
        check(f"{name}:confusion_matrix_recomputed", cm.tolist() == m["confusion_matrix"])
        # labels: the class order stored INSIDE each checkpoint must equal ml/data/class_mapping.json
        ck = PROJECT_ROOT / m["checkpoint"]
        if ck.exists():
            if ck.is_dir():
                id2label = json.load(open(ck / "config.json", encoding="utf-8"))["id2label"]
                stored_classes = [id2label[str(i)] for i in range(len(id2label))]
            else:
                from ml.common.checkpoint import safe_torch_load
                stored_classes = list(safe_torch_load(ck)["classes"])
            check(f"{name}:class_order_matches_class_mapping", stored_classes == list(classes),
                  f"{len(stored_classes)} classes read from the checkpoint itself")
        lat = m.get("latency_ms", {})
        check(f"{name}:latency_protocol", all(v.get("runs") == 30 for v in lat.values()) and "cpu_batch1" in lat,
              "keys=" + ",".join(lat) + "; 5 warm-up + 30 timed forward passes, batch 1, synthetic input")
        if "legacy" in name:
            cmp_doc = json.load(open(PROJECT_ROOT / "ml" / "reports" / "model_comparison.json", encoding="utf-8"))
            check(f"{name}:labelled_as_third_party_reference",
                  "REFERENCE ONLY" in m.get("provenance", "")
                  and name in [r.get("eval_name") for r in cmp_doc.get("references", [])]
                  and name not in [r.get("eval_name") for r in cmp_doc.get("models", [])],
                  "provenance says REFERENCE ONLY; listed under 'references', never under 'models'")
        if ck.exists():
            actual = sha256(ck / "model.safetensors") if ck.is_dir() else sha256(ck)
            check(f"{name}:checkpoint_sha256_matches", actual == m["checkpoint_sha256"], actual[:16] + "...")
        else:
            check(f"{name}:checkpoint_exists", False, str(ck))

    for name, run in RUNS.items():
        d = PROJECT_ROOT / run
        s_file = d / "training_summary.json"
        if not s_file.is_file():
            check(f"{name}:training_completed", False, "no training_summary.json (run not finished)")
            continue
        s = json.load(open(s_file, encoding="utf-8"))
        hist = json.load(open(d / "history.json", encoding="utf-8"))
        check(f"{name}:history_matches_summary", len(hist) == s["epochs_completed"],
              f"{s['epochs_completed']} epochs recorded; planned {s.get('epochs_planned', 'n/a')}; stop: {s.get('stop_reason', 'n/a')}")
        check(f"{name}:test_split_not_used_in_training", s.get("test_split_used") is False)
        log = (d / "train.log").read_text(encoding="utf-8", errors="ignore") if (d / "train.log").is_file() else ""
        check(f"{name}:log_has_no_test_references", not re.search(r"\btest\b", log.replace("test_split_used", "")))
        best = max(hist, key=lambda h: (round(h["val_acc"], 12), -h["val_loss"]))
        check(f"{name}:best_epoch_is_validation_best", best["epoch"] == s["best_epoch"], f"best epoch {s['best_epoch']} by val_acc")

    for f in ("ml/vit/train_vit.py", "ml/common/train_classifier.py", "ml/chatbot/train_intent_gru.py"):
        src = (PROJECT_ROOT / f).read_text(encoding="utf-8")
        check(f"static:{f}:never_loads_image_test_split", 'load_split("test"' not in src and "allow_test=True" not in src)

    out = PROJECT_ROOT / "ml" / "reports" / "audit_report.json"
    json.dump({"all_passed": not failed, "failed": failed, "checks": results}, open(out, "w", encoding="utf-8"), indent=2)
    print("\nRESULT:", "ALL AUDIT CHECKS PASSED" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
