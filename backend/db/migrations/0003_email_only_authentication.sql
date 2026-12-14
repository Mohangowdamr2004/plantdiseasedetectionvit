-- migrate: foreign_keys=off
-- 0003: EMAIL-ONLY AUTHENTICATION. Phone-number / SMS sign-in is removed; the verified e-mail address is the one unique account identifier.
--
-- Why this migration rebuilds tables: SQLite cannot drop a UNIQUE column or change a CHECK constraint in place. The runner executes this file with foreign keys switched
-- OFF (the SQLite-documented procedure; with them ON, dropping `users` would cascade-delete every user-owned row), inside ONE transaction, and runs
-- `PRAGMA foreign_key_check` before COMMIT -- any violation rolls the whole migration back. A snapshot of the database is taken before this runs whenever it holds data.
--
-- What happens to existing data (nothing is deleted unless it is listed here, with its reason):
--   * users with an e-mail address ........ kept unchanged (their e-mail is stored trimmed + lower-case; the CHECK below makes that a database guarantee).
--   * users' phone numbers ................ the phone / phone_verified_at columns are dropped. A number was only ever a sign-in credential and is no longer used by anything.
--                                           It remains available ONLY in the automatic pre-migration snapshot (backend/instance/db_backups/).
--   * users with a phone number and NO e-mail  kept, with all of their data, but set to status 'suspended': they have no way to sign in any more and are never
--                                           deleted automatically. An operator can delete them (python -m backend.auth.cli purge-legacy) or, if the person asks, restore
--                                           access by attaching a verified e-mail address (python -m backend.auth.cli attach-email).
--   * sessions created with SMS ........... not copied (an ephemeral credential of a removed method: those users are signed out and sign in with e-mail).
--   * pending one-time codes for SMS / for the removed 'add_contact' purpose .... not copied (they live at most 10 minutes).
--   * signup_tokens ....................... table dropped: the registration flow no longer has a separate "verified, now complete your profile" step; the account is
--                                           created in the same request that verifies the code. Rows were proofs that lived at most 15 minutes.

CREATE TABLE users_new (
    id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL CHECK (length(full_name) BETWEEN 1 AND 100),
    email TEXT UNIQUE,                       -- the account identifier: verified, trimmed, lower-case (NULL only for a suspended legacy phone-only account)
    email_verified_at REAL,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'suspended')),
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_login_at REAL,
    CHECK (email IS NOT NULL OR status = 'suspended'),
    CHECK (email IS NULL OR email_verified_at IS NOT NULL),
    CHECK (email IS NULL OR (email = lower(email) AND email = trim(email) AND length(email) <= 254))
);

INSERT INTO users_new (id, full_name, email, email_verified_at, role, status, created_at, updated_at, last_login_at)
SELECT id, full_name, lower(trim(email)), email_verified_at, role, CASE WHEN email IS NULL THEN 'suspended' ELSE status END, created_at, updated_at, last_login_at
FROM users;

DROP TABLE users;
ALTER TABLE users_new RENAME TO users;

CREATE TABLE auth_sessions_new (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL UNIQUE,
    prev_token_hash TEXT,
    prev_valid_until REAL,
    created_at REAL NOT NULL,
    last_seen_at REAL NOT NULL,
    rotated_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    idle_expires_at REAL NOT NULL,
    auth_method TEXT NOT NULL DEFAULT 'email' CHECK (auth_method = 'email'),
    user_agent TEXT,
    revoked_at REAL
);

INSERT INTO auth_sessions_new (id, user_id, token_hash, prev_token_hash, prev_valid_until, created_at, last_seen_at, rotated_at, expires_at, idle_expires_at, auth_method, user_agent, revoked_at)
SELECT id, user_id, token_hash, prev_token_hash, prev_valid_until, created_at, last_seen_at, rotated_at, expires_at, idle_expires_at, 'email', user_agent,
       CASE WHEN revoked_at IS NULL AND user_id IN (SELECT id FROM users WHERE email IS NULL) THEN CAST(strftime('%s', 'now') AS REAL) ELSE revoked_at END
FROM auth_sessions WHERE auth_method = 'email';

DROP TABLE auth_sessions;
ALTER TABLE auth_sessions_new RENAME TO auth_sessions;
CREATE INDEX idx_sessions_user ON auth_sessions(user_id);
CREATE INDEX idx_sessions_prev ON auth_sessions(prev_token_hash);

CREATE TABLE otp_challenges_new (
    id TEXT PRIMARY KEY,
    purpose TEXT NOT NULL CHECK (purpose IN ('register', 'login', 'delete_account')),
    contact_hash TEXT NOT NULL,              -- HMAC of the normalised e-mail address (the address itself is not stored here)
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

INSERT INTO otp_challenges_new (id, purpose, contact_hash, user_id, code_hash, deliverable, created_at, expires_at, attempts, max_attempts, consumed_at, superseded_at)
SELECT id, purpose, contact_hash, user_id, code_hash, deliverable, created_at, expires_at, attempts, max_attempts, consumed_at, superseded_at
FROM otp_challenges WHERE channel = 'email' AND purpose IN ('register', 'login', 'delete_account');

DROP TABLE otp_challenges;
ALTER TABLE otp_challenges_new RENAME TO otp_challenges;
CREATE INDEX idx_otp_contact ON otp_challenges(contact_hash, purpose, created_at);
CREATE INDEX idx_otp_expiry ON otp_challenges(expires_at);

DROP TABLE signup_tokens;
