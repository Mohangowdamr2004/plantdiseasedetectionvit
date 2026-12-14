-- 0005: OpenAI-style multimodal layer (additive only: nothing existing is altered or dropped).
--
--   ai_consents ........... one row per (user, scope): the user's explicit, versioned consent to send an uploaded photograph to the external AI provider. Revoking sets revoked_at
--                           (the row is kept as the record that the choice was made). A newer consent text version invalidates an older consent.
--   ai_vision_reports ..... the AI visual assessment of one saved detection (text only, never the photograph), so the result page, the history and the assistant can show it again
--                           without a second paid call. The ORIGINAL ML prediction stays in user_predictions, untouched; the two are never merged.
-- Both tables belong to a user and disappear with the account; the report also disappears with the detection it describes.

CREATE TABLE ai_consents (
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    scope TEXT NOT NULL CHECK (scope IN ('image_analysis')),
    version TEXT NOT NULL,
    granted_at REAL NOT NULL,
    revoked_at REAL,
    PRIMARY KEY (user_id, scope)
);

CREATE TABLE ai_vision_reports (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    prediction_id TEXT REFERENCES user_predictions(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    model TEXT NOT NULL,
    with_ml_context INTEGER NOT NULL DEFAULT 0 CHECK (with_ml_context IN (0, 1)),
    assessment_json TEXT NOT NULL,
    comparison_json TEXT NOT NULL,
    ml_json TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER
);

CREATE INDEX idx_vision_user_time ON ai_vision_reports(user_id, created_at DESC);
CREATE INDEX idx_vision_prediction ON ai_vision_reports(prediction_id);
