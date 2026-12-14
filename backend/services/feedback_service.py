"""
feedback_service.py
-------------------
Auditable workflow for collecting VERIFIED INCORRECT predictions, so they can be prepared for a FUTURE, separate, human-approved retraining.

  * It changes NO model weight, NO threshold and NO reference index. Nothing here (and nothing in the retrieval pipeline) learns from a submission.
  * A user submission ("this prediction is wrong; I believe it is <class>") is stored as `pending`. Pending feedback is NOT ground truth.
  * Only a human REVIEWER (command line: python -m ml.feedback.review) can mark it `verified_incorrect` with a verified label, or `rejected` / `needs_info`.
    The API has no review or admin endpoint, so no unauthenticated caller can verify anything.
  * Every state change is written to an append-only audit table (who, when, what).
  * The photograph is stored only if the user explicitly consented; it is re-encoded (metadata stripped) and named by its SHA-256.
  * Export (python -m ml.feedback.export_retraining_manifest) lists ONLY verified-incorrect, consented submissions whose image exists, with full provenance, and
    states that retraining must be a separate, reviewed experiment (checkpoints are never overwritten; the evaluation test split is never mixed in).
"""

import hashlib
import io
import json
import re
import sqlite3
import threading
import time
from pathlib import Path

from PIL import Image

STATUSES = ("pending", "verified_incorrect", "rejected", "needs_info")
SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    analysis_id TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    model_predictions_json TEXT NOT NULL,
    analysis_status TEXT NOT NULL,
    claimed_label TEXT NOT NULL,
    note TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    consent_store_image INTEGER NOT NULL DEFAULT 0,
    image_sha256 TEXT,
    image_file TEXT,
    verified_label TEXT,
    reviewer TEXT,
    reviewed_at REAL,
    review_note TEXT
);
CREATE INDEX IF NOT EXISTS idx_fb_client ON feedback(client_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_fb_status ON feedback(status);
CREATE TABLE IF NOT EXISTS feedback_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    feedback_id INTEGER NOT NULL,
    at REAL NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    details_json TEXT
);
"""
MAX_PENDING_PER_CLIENT = 50


class FeedbackError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


class FeedbackService:
    def __init__(self, db_path, images_dir, classes):
        self.db_path, self.images_dir, self.classes = Path(db_path), Path(images_dir), list(classes)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _audit(c, fid, actor, action, details=None):
        c.execute("INSERT INTO feedback_audit (feedback_id, at, actor, action, details_json) VALUES (?,?,?,?,?)", (fid, time.time(), actor, action, json.dumps(details or {})))

    # ---------------------------------------------------------------- submission (the only thing the API can do)
    def submit(self, client_id, snapshot, claimed_label, note="", consent=False, image=None):
        """image: PIL image or None. snapshot: the server-side record of the analysis being disputed."""
        if snapshot is None:
            raise FeedbackError("unknown_analysis", "This analysis is not known to the server (it may have expired); analyse the photograph again before sending feedback.")
        if claimed_label not in self.classes:
            raise FeedbackError("invalid_label", "The suggested label must be one of the 36 classes Plantify supports.")
        if claimed_label == snapshot["primary_label"]:
            raise FeedbackError("not_a_correction", "The suggested label equals the prediction; feedback is only collected for predictions you believe are wrong.")
        note = (note or "").strip()[:500]
        sha = file = None
        if consent and image is not None:
            buf = io.BytesIO()
            img = image.convert("RGB")
            s = min(1.0, 1024 / max(img.size))
            if s < 1:
                img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
            img.save(buf, format="JPEG", quality=90)          # re-encoded: metadata (EXIF / GPS) is dropped
            sha = hashlib.sha256(buf.getvalue()).hexdigest()
            self.images_dir.mkdir(parents=True, exist_ok=True)
            file = f"{sha}.jpg"
            (self.images_dir / file).write_bytes(buf.getvalue())
        with self._lock, self._conn() as c:
            n = c.execute("SELECT COUNT(*) FROM feedback WHERE client_id=? AND status='pending'", (client_id,)).fetchone()[0]
            if n >= MAX_PENDING_PER_CLIENT:
                raise FeedbackError("too_many_pending", "Too many unreviewed submissions from this browser; please wait for review.")
            cur = c.execute(
                "INSERT INTO feedback (client_id, created_at, analysis_id, predicted_label, model_predictions_json, analysis_status, claimed_label, note, status, consent_store_image, image_sha256, image_file) "
                "VALUES (?,?,?,?,?,?,?,?,'pending',?,?,?)",
                (client_id, time.time(), snapshot.get("analysis_id", ""), snapshot["primary_label"], json.dumps(snapshot["models"]), snapshot["status"], claimed_label, note,
                 int(bool(consent and file)), sha, file))
            self._audit(c, cur.lastrowid, f"client:{client_id[:8]}", "submitted", {"claimed_label": claimed_label, "image_stored": bool(file)})
            return cur.lastrowid

    def list_for_client(self, client_id, limit=50):
        with self._conn() as c:
            rows = c.execute("SELECT id, created_at, predicted_label, claimed_label, status, consent_store_image, note FROM feedback WHERE client_id=? ORDER BY id DESC LIMIT ?",
                             (client_id, limit)).fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- review (command line only)
    def list_all(self, status=None):
        with self._conn() as c:
            q, a = "SELECT * FROM feedback", ()
            if status:
                q, a = q + " WHERE status=?", (status,)
            return [dict(r) for r in c.execute(q + " ORDER BY id", a).fetchall()]

    def get(self, fid):
        with self._conn() as c:
            r = c.execute("SELECT * FROM feedback WHERE id=?", (fid,)).fetchone()
        return dict(r) if r else None

    def review(self, fid, reviewer, decision, verified_label=None, note=""):
        if decision not in ("verified_incorrect", "rejected", "needs_info"):
            raise FeedbackError("invalid_decision", "decision must be verified_incorrect, rejected or needs_info")
        if not re.fullmatch(r"[A-Za-z0-9 ._@-]{2,60}", reviewer or ""):
            raise FeedbackError("invalid_reviewer", "a reviewer name (2-60 characters) is required for the audit log")
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM feedback WHERE id=?", (fid,)).fetchone()
            if row is None:
                raise FeedbackError("not_found", f"no feedback with id {fid}")
            if decision == "verified_incorrect":
                if verified_label not in self.classes:
                    raise FeedbackError("invalid_label", "verified_incorrect requires the VERIFIED correct label (one of the 36 classes)")
                if verified_label == row["predicted_label"]:
                    raise FeedbackError("not_incorrect", "the verified label equals the model's prediction: the prediction was not incorrect")
            c.execute("UPDATE feedback SET status=?, verified_label=?, reviewer=?, reviewed_at=?, review_note=? WHERE id=?",
                      (decision, verified_label if decision == "verified_incorrect" else None, reviewer, time.time(), (note or "")[:500], fid))
            self._audit(c, fid, f"reviewer:{reviewer}", decision, {"verified_label": verified_label, "note": (note or "")[:500], "previous_status": row["status"]})

    def audit_log(self, fid):
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT at, actor, action, details_json FROM feedback_audit WHERE feedback_id=? ORDER BY id", (fid,)).fetchall()]

    def delete_for_client(self, client_id):
        """Removes everything submitted under one client id (used when an account is deleted: its feedback partition is `user-<id>`), including stored photographs not referenced by another submission."""
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT id, image_file FROM feedback WHERE client_id=?", (client_id,)).fetchall()
            for r in rows:
                c.execute("DELETE FROM feedback_audit WHERE feedback_id=?", (r["id"],))
            c.execute("DELETE FROM feedback WHERE client_id=?", (client_id,))
            for r in rows:
                if r["image_file"] and not c.execute("SELECT 1 FROM feedback WHERE image_file=?", (r["image_file"],)).fetchone():
                    try:
                        (self.images_dir / r["image_file"]).unlink()
                    except OSError:
                        pass
        return len(rows)
