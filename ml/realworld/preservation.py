"""
preservation.py  (Phase 8)
--------------------------
Records / verifies SHA-256 hashes of every asset the real-world study promised not to modify: the three original checkpoints (+ the legacy ViT), the original Qdrant store
(vector database), the knowledge base, the disease-description file, the original analysis configuration and validation artifacts, the feedback / history databases,
the PlantVillage manifest and class mapping, and the model reports of the original study.

    python -m ml.realworld.preservation record      (first run: BEFORE any change was made to the project -- written once, never overwritten)
    python -m ml.realworld.preservation verify
"""
import hashlib
import json
import sys
from pathlib import Path

from ml.common.plantvillage_data import PROJECT_ROOT

OUT = PROJECT_ROOT / "ml" / "reports" / "realworld" / "preserved_assets_sha256.json"
ROOTS = ["ml/vit/runs/vit_b16_v1", "ml/mobilenet/runs/mnv2_v1", "ml/cnn/runs/cnn_v1", "legacy_flask_app/models/trained_model", "backend/rag_store", "legacy_flask_app/knowledge_base",
         "legacy_flask_app/disease_description.json", "backend/analysis_config.json", "backend/validation_artifacts", "backend/instance/feedback.db", "backend/instance/history.db",
         "ml/data/manifest.csv", "ml/data/class_mapping.json", "ml/reports/model_comparison.json", "ml/reports/field/external_eval.json", "ml/reports/field/policy_tuning.json",
         "backend/reference_images"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect():
    out = {}
    for r in ROOTS:
        p = PROJECT_ROOT / r
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts and f.name != ".lock")
        for f in files:
            out[str(f.relative_to(PROJECT_ROOT)).replace("\\", "/")] = sha(f)
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if mode == "record":
        if OUT.exists():
            raise SystemExit("hashes were already recorded; refusing to overwrite the pre-change record")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        data = collect()
        OUT.write_text(json.dumps({"note": "SHA-256 recorded BEFORE any change of the real-world study", "files": data}, indent=1), encoding="utf-8")
        print("recorded", len(data), "files")
        return
    ref = json.loads(OUT.read_text(encoding="utf-8"))["files"]
    now = collect()
    changed = [f for f in ref if f in now and now[f] != ref[f]]
    missing = [f for f in ref if f not in now]
    added = [f for f in now if f not in ref]
    print(f"{len(ref)} recorded files: {len(changed)} changed, {len(missing)} missing, {len(added)} new files under the same roots")
    for f in changed[:20]:
        print("  CHANGED", f)
    for f in missing[:20]:
        print("  MISSING", f)
    sys.exit(1 if changed or missing else 0)


if __name__ == "__main__":
    main()
