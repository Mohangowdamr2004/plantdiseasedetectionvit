"""
history_service.py
------------------
Prediction history in SQLite (stdlib sqlite3, parameterised queries only).

Privacy: only the prediction metadata is stored -- the uploaded image itself is NOT saved.
History is partitioned by an opaque client id (the React app generates a random UUID per browser and
sends it in the `X-Client-Id` header). This is NOT authentication; anyone who knows an id can read that
partition. The legacy Flask app still has real user accounts.
"""

import json
import re
import sqlite3
import threading
import time
from pathlib import Path

CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    model_key TEXT NOT NULL,
    raw_label TEXT NOT NULL,
    plant TEXT NOT NULL,
    disease TEXT NOT NULL,
    is_healthy INTEGER NOT NULL,
    confidence REAL NOT NULL,
    low_confidence INTEGER NOT NULL,
    filename TEXT,
    top_k_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pred_client ON predictions(client_id, created_at DESC);
"""


class HistoryService:
    def __init__(self, db_path, max_rows_per_client=200):
        self.db_path = Path(db_path)
        self.max_rows = max_rows_per_client
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def valid_client_id(value):
        return bool(value) and bool(CLIENT_ID_RE.match(value))

    def add(self, client_id, result, filename=None):
        p = result["prediction"]
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO predictions (client_id, created_at, model_key, raw_label, plant, disease, is_healthy, "
                "confidence, low_confidence, filename, top_k_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (client_id, time.time(), result["model"]["key"], p["raw_label"], p["plant"], p["disease"],
                 int(p["is_healthy"]), p["confidence"], int(result["low_confidence"]), (filename or "")[:120],
                 json.dumps(result["top_k"])))
            c.execute("DELETE FROM predictions WHERE client_id=? AND id NOT IN ("
                      "SELECT id FROM predictions WHERE client_id=? ORDER BY created_at DESC, id DESC LIMIT ?)",
                      (client_id, client_id, self.max_rows))
            return cur.lastrowid

    def list(self, client_id, limit=50, offset=0):
        with self._conn() as c:
            rows = c.execute("SELECT * FROM predictions WHERE client_id=? ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                             (client_id, limit, offset)).fetchall()
            total = c.execute("SELECT COUNT(*) FROM predictions WHERE client_id=?", (client_id,)).fetchone()[0]
        items = [{"id": r["id"], "created_at": r["created_at"], "model_key": r["model_key"], "raw_label": r["raw_label"],
                  "plant": r["plant"], "disease": r["disease"], "is_healthy": bool(r["is_healthy"]),
                  "confidence": r["confidence"], "low_confidence": bool(r["low_confidence"]),
                  "filename": r["filename"], "top_k": json.loads(r["top_k_json"])} for r in rows]
        return items, total

    def clear(self, client_id):
        with self._lock, self._conn() as c:
            return c.execute("DELETE FROM predictions WHERE client_id=?", (client_id,)).rowcount
