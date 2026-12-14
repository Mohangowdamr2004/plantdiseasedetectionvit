"""
export_retraining_manifest.py
-----------------------------
Prepares a retraining CANDIDATE manifest from verified feedback. It does NOT retrain anything, does not touch any checkpoint, and nothing consumes its output
automatically.

Included: submissions with status == verified_incorrect (a human reviewer set the correct label), whose user CONSENTED to storing the photograph, whose
stored image still exists and still matches its recorded SHA-256. Excluded: pending / rejected / needs_info submissions, submissions without consent or image.

Output (ml/feedback/exports/<timestamp>/): manifest.csv, EXPORT_README.txt (provenance + conditions), manifest.sha256.
Conditions for any future use (also written into the README): retraining must be a separate, reviewed experiment with its own run directory; existing checkpoints
are never overwritten; the held-out PlantVillage test split and the external evaluation sets must never be mixed into training; user photographs are real-world
images and the effect of adding them must be measured on independent data before any claim is made.

    python -m ml.feedback.export_retraining_manifest [--out-dir ml/feedback/exports]
"""

import argparse
import csv
import datetime
import hashlib
import json
import shutil

from backend.config import Config
from ml.common.plantvillage_data import PROJECT_ROOT
from ml.feedback.review import service

README = """Retraining candidate manifest (generated {when})
================================================
Rows: {n}  (verified-incorrect predictions, consented images only)

* Labels were set by a human reviewer (column reviewer), not by a model and not by the submitting user alone.
* This file is INPUT FOR A FUTURE, SEPARATE retraining experiment. Nothing has been retrained. No checkpoint, threshold or reference index was modified.
* Conditions: (1) new run directory, existing checkpoints are never overwritten; (2) never mix in the held-out PlantVillage test split or any external
  evaluation set; (3) split these images by source/photographer before use; (4) measure any change on independent real-world data; (5) respect the user's
  consent (photographs were submitted for improving the models; do not redistribute).
* Images are the re-encoded copies in {images} (EXIF/GPS removed), named by SHA-256.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "ml" / "feedback" / "exports"))
    a = ap.parse_args()
    svc = service()
    rows, skipped = [], {"not_verified": 0, "no_consent_or_image": 0, "image_missing_or_modified": 0}
    for r in svc.list_all():
        if r["status"] != "verified_incorrect":
            skipped["not_verified"] += 1
            continue
        if not (r["consent_store_image"] and r["image_file"]):
            skipped["no_consent_or_image"] += 1
            continue
        f = Config.FEEDBACK_IMAGES_DIR / r["image_file"]
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != r["image_sha256"]:
            skipped["image_missing_or_modified"] += 1
            continue
        rows.append({"feedback_id": r["id"], "image_file": r["image_file"], "image_sha256": r["image_sha256"], "verified_label": r["verified_label"],
                     "model_prediction": r["predicted_label"], "user_claimed_label": r["claimed_label"], "model_predictions_json": r["model_predictions_json"],
                     "submitted_at": datetime.datetime.fromtimestamp(r["created_at"]).isoformat(timespec="seconds"),
                     "reviewer": r["reviewer"], "reviewed_at": datetime.datetime.fromtimestamp(r["reviewed_at"]).isoformat(timespec="seconds")})
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = PROJECT_ROOT / a.out_dir if not str(a.out_dir).startswith(("/", "C:", "c:")) else __import__("pathlib").Path(a.out_dir)
    out = out / stamp
    out.mkdir(parents=True, exist_ok=True)
    cols = ["feedback_id", "image_file", "image_sha256", "verified_label", "model_prediction", "user_claimed_label", "model_predictions_json", "submitted_at", "reviewer", "reviewed_at"]
    with open(out / "manifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    (out / "EXPORT_README.txt").write_text(README.format(when=datetime.datetime.now().isoformat(timespec="seconds"), n=len(rows), images=str(Config.FEEDBACK_IMAGES_DIR)), encoding="utf-8")
    (out / "manifest.sha256").write_text(hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest() + "  manifest.csv\n", encoding="utf-8")
    print(json.dumps({"exported_rows": len(rows), "skipped": skipped, "directory": str(out)}))
    return out


if __name__ == "__main__":
    main()
