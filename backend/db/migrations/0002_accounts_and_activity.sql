-- 0002: accounts, sessions, one-time-code challenges, user-owned prediction history, assistant conversations, activity timeline, audit log.
-- Ids exposed to clients are random (uuid4 hex) so they cannot be enumerated; every user-owned table references users(id) ON DELETE CASCADE, so deleting a
-- user removes every record they own in one transaction. Contacts are stored only once VERIFIED (the CHECK constraints make an unverified contact impossible).

CREATE TABLE users (
    id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL CHECK (length(full_name) BETWEEN 1 AND 100),
    email TEXT UNIQUE,                       -- normalised: trimmed, lower-case
    email_verified_at REAL,
    phone TEXT UNIQUE,                       -- normalised E.164, e.g. +919876543210
    phone_verified_at REAL,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'suspended')),
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_login_at REAL,
    CHECK (email IS NOT NULL OR phone IS NOT NULL),
    CHECK (email IS NULL OR email_verified_at IS NOT NULL),
    CHECK (phone IS NULL OR phone_verified_at IS NOT NULL)
);

CREATE TABLE user_profiles (
    user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    photo_file TEXT,                         -- file name inside the avatar directory (re-encoded, metadata stripped); never a client-supplied name
    language TEXT NOT NULL DEFAULT 'en',
    country TEXT CHECK (country IS NULL OR length(country) <= 80),
    state TEXT CHECK (state IS NULL OR length(state) <= 80),
    district TEXT CHECK (district IS NULL OR length(district) <= 80),
    farming_role TEXT CHECK (farming_role IS NULL OR farming_role IN ('farmer', 'student', 'researcher', 'professional', 'general')),
    updated_at REAL NOT NULL
);

CREATE TABLE user_preferred_crops (
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    crop TEXT NOT NULL,
    PRIMARY KEY (user_id, crop)
);

CREATE TABLE user_preferences (
    user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    theme TEXT NOT NULL DEFAULT 'system' CHECK (theme IN ('system', 'light', 'dark')),
    notifications INTEGER NOT NULL DEFAULT 0 CHECK (notifications IN (0, 1)),
    retain_images INTEGER NOT NULL DEFAULT 0 CHECK (retain_images IN (0, 1)),   -- explicit opt-in: analysed photographs are kept only when this is 1
    updated_at REAL NOT NULL
);

CREATE TABLE auth_sessions (
    id TEXT PRIMARY KEY,                     -- public session id (used for the CSRF token and the "your sessions" list); NOT the secret
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL UNIQUE,         -- SHA-256 of the 256-bit random cookie value; the cookie value itself is never stored
    prev_token_hash TEXT,                    -- the previous value, honoured for a short grace period after rotation (parallel requests)
    prev_valid_until REAL,
    created_at REAL NOT NULL,
    last_seen_at REAL NOT NULL,
    rotated_at REAL NOT NULL,
    expires_at REAL NOT NULL,                -- absolute lifetime
    idle_expires_at REAL NOT NULL,           -- sliding idle timeout
    auth_method TEXT NOT NULL CHECK (auth_method IN ('email', 'sms')),
    user_agent TEXT,
    revoked_at REAL
);
CREATE INDEX idx_sessions_user ON auth_sessions(user_id);
CREATE INDEX idx_sessions_prev ON auth_sessions(prev_token_hash);

CREATE TABLE otp_challenges (
    id TEXT PRIMARY KEY,
    purpose TEXT NOT NULL CHECK (purpose IN ('register', 'login', 'add_contact', 'delete_account')),
    channel TEXT NOT NULL CHECK (channel IN ('email', 'sms')),
    contact_hash TEXT NOT NULL,              -- HMAC of the normalised contact (the contact itself is not stored here)
    user_id TEXT REFERENCES users(id) ON DELETE CASCADE,
    code_hash TEXT NOT NULL,                 -- HMAC(secret, challenge id | purpose | contact hash | code): the code itself is never stored
    deliverable INTEGER NOT NULL DEFAULT 1,  -- 0 for decoys (unknown account / already registered): same API behaviour, nothing valid was sent
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL,
    consumed_at REAL,
    superseded_at REAL
);
CREATE INDEX idx_otp_contact ON otp_challenges(contact_hash, purpose, created_at);
CREATE INDEX idx_otp_expiry ON otp_challenges(expires_at);

CREATE TABLE signup_tokens (                -- proof that a contact was verified, valid for the single "complete registration" call
    id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    channel TEXT NOT NULL CHECK (channel IN ('email', 'sms')),
    contact TEXT NOT NULL,                   -- normalised; kept only until the account is created or the token expires (<= 15 minutes)
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    consumed_at REAL
);

CREATE TABLE rate_limit_events (
    bucket TEXT NOT NULL,                    -- e.g. otp_send:contact, otp_send:ip, otp_verify:ip
    key TEXT NOT NULL,                       -- HMAC of the contact / IP (never the raw value)
    ts REAL NOT NULL
);
CREATE INDEX idx_rate ON rate_limit_events(bucket, key, ts);

CREATE TABLE user_predictions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    analysis_id TEXT,
    created_at REAL NOT NULL,
    crop TEXT,                               -- NULL when no diagnosis was made (unsuitable image)
    disease TEXT,
    raw_label TEXT,
    is_healthy INTEGER CHECK (is_healthy IS NULL OR is_healthy IN (0, 1)),
    status TEXT NOT NULL,                    -- CONFIRMED | UNCERTAIN | REJECTED (the analysis verdict) | SINGLE_MODEL (one-model prediction: it has no confirmation step)
    tier TEXT NOT NULL CHECK (tier IN ('CONFIRMED', 'PROBABLE', 'UNCERTAIN', 'UNSUPPORTED', 'UNSUITABLE', 'SINGLE_MODEL')),
    fused_confidence REAL CHECK (fused_confidence IS NULL OR (fused_confidence >= 0 AND fused_confidence <= 1)),
    model_scores_json TEXT NOT NULL,         -- [{key, label, predicted_label, confidence, calibrated_confidence}]
    processing_ms REAL,
    filename TEXT,
    image_file TEXT,                         -- NULL unless the user opted in to image retention (then: file name in the user's private image directory)
    result_json TEXT NOT NULL                -- compact, re-openable summary of the result (no photograph, no per-class score vectors)
);
CREATE INDEX idx_userpred_user_time ON user_predictions(user_id, created_at DESC);
CREATE INDEX idx_userpred_user_crop ON user_predictions(user_id, crop);
CREATE INDEX idx_userpred_user_tier ON user_predictions(user_id, tier);

CREATE TABLE conversations (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL CHECK (length(title) BETWEEN 1 AND 120),
    context_label TEXT,                      -- optional crop/condition class the conversation was started about
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX idx_conv_user_updated ON conversations(user_id, updated_at DESC);

CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    sender TEXT NOT NULL CHECK (sender IN ('user', 'assistant')),
    text TEXT NOT NULL,
    created_at REAL NOT NULL,
    grounded INTEGER CHECK (grounded IS NULL OR grounded IN (0, 1)),
    sources_json TEXT,                       -- exactly the sources the retrieval step returned; NULL when there were none (never fabricated)
    meta_json TEXT
);
CREATE INDEX idx_msg_conv ON messages(conversation_id, id);

CREATE TABLE user_activity (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    created_at REAL NOT NULL,
    details_json TEXT                        -- non-sensitive context only (never passwords, codes, session secrets, contacts)
);
CREATE INDEX idx_activity_user_time ON user_activity(user_id, created_at DESC);

CREATE TABLE audit_log (                    -- security / operations log; deliberately has NO foreign key to users so it survives account deletion (it holds no contact data)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    actor_user_id TEXT,
    action TEXT NOT NULL,
    target_type TEXT,
    target_id TEXT,
    outcome TEXT NOT NULL,
    ip_key TEXT,                             -- HMAC of the client address
    details_json TEXT
);
CREATE INDEX idx_audit_time ON audit_log(at DESC);
CREATE INDEX idx_audit_actor ON audit_log(actor_user_id, at DESC);
