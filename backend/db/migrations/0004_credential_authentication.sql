-- migrate: foreign_keys=off
-- 0004: CREDENTIAL AUTHENTICATION (username / e-mail + password). The one-time-code (OTP) sign-in of migration 0003 is removed.
--
-- Same method as 0003: SQLite cannot add a NOT NULL UNIQUE column or change CHECK constraints in place, so `users` and `auth_sessions` are rebuilt with foreign keys OFF
-- inside ONE transaction, and `PRAGMA foreign_key_check` must be empty before COMMIT (otherwise everything rolls back). The runner takes a snapshot of the database before
-- applying this to a database that holds data; restoring that snapshot (python -m backend.db.backup --restore <file>) is the way back to the OTP schema.
--
-- What happens to existing data (nothing is deleted unless it is listed here, with its reason):
--   * every user row ......................... kept, with all the data they own (profile, preferences, crops, predictions, conversations, messages, activity, feedback keys).
--   * username ............................... NEW, unique, lower-case. Existing accounts get a neutral generated one ("user_" + the first 16 characters of their random id); they can
--                                             choose their own after they sign in.
--   * password_hash .......................... NEW. NULL for every existing account: they never had a password. Such an account CANNOT sign in until an administrator sets one
--                                             (python -m backend.auth.cli set-password ...). There is deliberately no self-service claim: without e-mail verification, anyone
--                                             who knew an address could take the account over. The login screen never says which accounts are in this state.
--   * email .................................. kept as the user's (now unverified) contact address, unique, trimmed + lower-case. email_verified_at is dropped (verification is gone).
--   * legacy accounts without an e-mail address (suspended phone-only accounts from 0003) .... kept, still suspended, no way in until an operator attaches an address.
--   * sessions ............................... not copied: they were created by the removed one-time-code sign-in. Everybody signs in again with a password (see above).
--   * otp_challenges table ................... dropped (pending one-time codes lived at most 10 minutes; nothing else referenced it).
--   * rate_limit_events of the one-time-code buckets ... deleted (transient counters of a removed mechanism).
--   * audit_log / user_activity history ...... untouched (old rows still describe past sign-ins; they hold no codes and no addresses).

CREATE TABLE users_new (
    id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL CHECK (length(full_name) BETWEEN 1 AND 100),
    username TEXT NOT NULL UNIQUE,           -- lower-case; uniqueness is therefore case-insensitive
    email TEXT UNIQUE,                       -- contact address, NOT verified; trimmed + lower-case (NULL only for a suspended legacy phone-only account)
    password_hash TEXT,                      -- Argon2id hash only; NULL = no password yet (legacy account awaiting an administrator)
    password_changed_at REAL,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'suspended')),
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_login_at REAL,
    CHECK (length(username) BETWEEN 3 AND 30 AND username = lower(username) AND username NOT GLOB '*[^a-z0-9._-]*'),
    CHECK (password_hash IS NULL OR password_hash LIKE '$argon2id$%'),     -- a plaintext password can never be stored
    CHECK (email IS NOT NULL OR status = 'suspended'),
    CHECK (email IS NULL OR (email = lower(email) AND email = trim(email) AND length(email) <= 254))
);

INSERT INTO users_new (id, full_name, username, email, password_hash, password_changed_at, role, status, created_at, updated_at, last_login_at)
SELECT id, full_name, 'user_' || substr(id, 1, 16), email, NULL, NULL, role, status, created_at, updated_at, last_login_at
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
    auth_method TEXT NOT NULL DEFAULT 'password' CHECK (auth_method = 'password'),
    persistent INTEGER NOT NULL DEFAULT 0 CHECK (persistent IN (0, 1)),   -- 1 = "remember me" (persistent cookie, longer lifetime)
    user_agent TEXT,
    revoked_at REAL
);

DROP TABLE auth_sessions;
ALTER TABLE auth_sessions_new RENAME TO auth_sessions;
CREATE INDEX idx_sessions_user ON auth_sessions(user_id);
CREATE INDEX idx_sessions_prev ON auth_sessions(prev_token_hash);

DROP TABLE otp_challenges;
DELETE FROM rate_limit_events WHERE bucket LIKE 'otp_%';
