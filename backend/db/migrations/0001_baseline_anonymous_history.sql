-- 0001: baseline = the schema that already existed in backend/instance/history.db before the account system (anonymous, per-browser prediction history).
-- Idempotent on purpose: an existing database already has this table (created by HistoryService) and must not be altered by this migration.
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
