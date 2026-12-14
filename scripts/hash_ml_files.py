"""
Proves that the machine-learning files did not change: SHA-256 of every model checkpoint, model / training / evaluation code, class mapping, thresholds and fusion configuration, the
RAG vector store metadata and the disease knowledge base.

    .venv-1\\Scripts\\python.exe scripts\\hash_ml_files.py backups\\pre_v7_insights\\ML_BASELINE_SHA256.json            # write a baseline
    .venv-1\\Scripts\\python.exe scripts\\hash_ml_files.py --compare backups\\pre_v7_insights\\ML_BASELINE_SHA256.json   # compare the current files with a baseline (exit 1 on any difference)
"""

import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOTS = ["ml/vit", "ml/mobilenet", "ml/cnn", "ml/common", "ml/field", "ml/realworld", "ml/ood", "ml/data/class_mapping.json",
         "backend/model_registry.json", "backend/analysis_config_v3.json", "backend/analysis_config.json", "backend/analysis_config_v1.json",
         "backend/rag_topic_detector.json", "backend/services/model_registry.py", "backend/services/prediction_service.py", "backend/services/domain_gates.py",
         "backend/rag_store/meta.json", "legacy_flask_app/knowledge_base"]
SKIP_DIRS = {"__pycache__", ".pytest_cache"}


def sha(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            d.update(b)
    return d.hexdigest()


def collect():
    res = {}

    def add(p):
        res[os.path.relpath(p, REPO).replace("\\", "/")] = sha(p)
    for r in ROOTS:
        p = REPO / r
        if p.is_file():
            add(p)
        elif p.is_dir():
            for dp, dn, fn in os.walk(p):
                dn[:] = [d for d in dn if d not in SKIP_DIRS]
                for f in fn:
                    if not f.endswith((".pyc", ".log")):
                        add(os.path.join(dp, f))
    for f in os.listdir(REPO / "backend"):
        if f.endswith(".npz"):
            add(REPO / "backend" / f)
    return res


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--compare":
        base = json.load(open(sys.argv[2], encoding="utf-8"))
        now = collect()
        changed = sorted(k for k in base if k in now and base[k] != now[k])
        missing = sorted(k for k in base if k not in now)
        added = sorted(k for k in now if k not in base)
        print(f"baseline files: {len(base)}; current files: {len(now)}; identical: {len(base) - len(changed) - len(missing)}")
        print("changed:", changed or "none")
        print("missing:", missing or "none")
        print("new:", added or "none")
        sys.exit(1 if changed or missing else 0)
    out = sys.argv[1]
    data = collect()
    json.dump(data, open(out, "w"), indent=0, sort_keys=True)
    print(len(data), "files hashed ->", out)
