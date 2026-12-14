"""GET /api/health, GET /api/models, GET /api/model/performance"""

import json
import re
import time

from flask import Blueprint, current_app, request, send_from_directory

from backend.utils.responses import error, ok

bp = Blueprint("models", __name__)
STARTED = time.time()


@bp.get("/api/health")
def health():
    svc = current_app.extensions["plantify"]
    models = svc["registry"].list_models()
    return ok({
        "status": "ok", "service": "plantify-backend", "uptime_seconds": round(time.time() - STARTED, 1),
        "device": str(svc["registry"].device),
        "models_available": [m["key"] for m in models if m["available"]],
        "models_unavailable": [m["key"] for m in models if not m["available"]],
        "knowledge_base_documents": len(svc["kb"].docs),
        "chatbot_rnn_loaded": svc["intent_model"] is not None,
        "image_validation": svc["validator"].summary(),
        "image_aware_analysis": {"available": svc["analysis"].available(), "primary_model": (svc["analysis"].cfg or {}).get("primary_model"),
                                 "vector_database": "Qdrant (embedded local mode)", "needs_external_api_key": False},
        "max_upload_mb": current_app.config["MAX_UPLOAD_MB"],
    })


@bp.get("/api/coverage")
def coverage():
    """V7 master pass (additive, read-only): the crops and conditions Plantify documents, read from the knowledge base (one document per supported class).
    Used by the dashboard's coverage section; no model is run and nothing is estimated."""
    crops = current_app.extensions["plantify"]["guidance"].supported_crops()
    return ok({"crops": [{"crop": c["crop"], "conditions": c["conditions"], "has_healthy_class": c["healthy_class"]} for c in crops],
               "n_crops": len(crops), "n_classes": sum(len(c["conditions"]) + (1 if c["healthy_class"] else 0) for c in crops),
               "source": "legacy_flask_app/knowledge_base/ (one document per supported crop/condition class)"})


@bp.get("/api/models")
def list_models():
    reg = current_app.extensions["plantify"]["registry"]
    include_all = request.args.get("all", "0").lower() in ("1", "true", "yes")   # ?all=1 also lists the preserved lab / v2 / legacy / archived CNN checkpoints
    return ok({"default": reg.default_key, "models": reg.list_models(include_all=include_all)})


@bp.get("/api/model/confusion-matrix/<eval_name>")
def confusion_matrix_image(eval_name):
    """Serves ml/reports/eval/<eval_name>/confusion_matrix.png (names are validated; no path traversal)."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", eval_name) or ".." in eval_name:
        return error("invalid_name", "Invalid evaluation name.", 400)
    base = current_app.config["PERFORMANCE_REPORT_FILE"].parent / "eval" / eval_name
    if not (base / "confusion_matrix.png").is_file():
        return error("not_found", "No confusion matrix has been generated for this evaluation.", 404)
    return send_from_directory(base, "confusion_matrix.png", mimetype="image/png")


@bp.get("/api/model/confusion-matrix-data/<eval_name>")
def confusion_matrix_data(eval_name):
    """V7 premium (additive, read-only): the confusion matrix of one laboratory-split evaluation as DATA, exactly as stored in ml/reports/eval/<name>/metrics.json
    (rows = actual class, columns = predicted class, class order = ml/data/class_mapping.json). Nothing is recomputed or altered; `mistakes` is a listing of the
    off-diagonal non-zero cells of that same matrix. These are LABORATORY test-split figures, not real-world accuracy."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", eval_name) or ".." in eval_name:
        return error("invalid_name", "Invalid evaluation name.", 400)
    base = current_app.config["PERFORMANCE_REPORT_FILE"].parent / "eval" / eval_name / "metrics.json"
    if not base.is_file():
        return error("not_found", "No evaluation data exists for this model.", 404)
    try:
        metrics = json.load(open(base, encoding="utf-8"))
        classes = json.load(open(current_app.config["CLASS_MAPPING_FILE"], encoding="utf-8"))["classes"]
        matrix = metrics["confusion_matrix"]
    except (OSError, ValueError, KeyError):
        return error("unreadable", "The evaluation data could not be read.", 500)
    n = len(classes)
    if len(matrix) != n or any(len(row) != n for row in matrix):
        return error("inconsistent", "The stored matrix does not match the class list.", 500)
    mistakes = [{"actual": classes[i], "predicted": classes[j], "count": matrix[i][j], "actual_total": sum(matrix[i])}
                for i in range(n) for j in range(n) if i != j and matrix[i][j] > 0]
    mistakes.sort(key=lambda m: (-m["count"], m["actual"], m["predicted"]))
    total = sum(map(sum, matrix))
    correct = sum(matrix[i][i] for i in range(n))
    return ok({"eval_name": eval_name, "model": metrics.get("model"), "classes": classes, "matrix": matrix, "n_test_images": total, "correct": correct,
               "accuracy": metrics.get("accuracy"), "mistakes": mistakes, "split": metrics.get("split"),
               "evidence_kind": "laboratory_test_split",
               "note": "Laboratory test split (single leaves on plain backgrounds, from the same source as the training photographs). Not real-world accuracy."})


@bp.get("/api/model/performance")
def performance():
    """Serves ml/reports/model_comparison.json exactly as produced by ml/evaluation/compare_models.py.
    If it has not been generated, says so -- never returns placeholder numbers."""
    path = current_app.config["PERFORMANCE_REPORT_FILE"]
    if not path.is_file():
        return ok({"available": False, "models": [], "references": [], "unavailable": [],
                   "message": "No evaluation report exists yet. Train the models and run "
                              "`python -m ml.evaluation.evaluate_model` then `python -m ml.evaluation.compare_models`."})
    try:
        doc = json.load(open(path, encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ok({"available": False, "models": [], "references": [], "unavailable": [],
                   "message": "The evaluation report exists but could not be read."})
    doc["available"] = bool(doc.get("models"))
    return ok(doc)
