# V7 Premium — Database architecture

Status: implemented and tested (see `docs/V7_FINAL_INTEGRATION_REPORT.md` for the test evidence).

## 1. What existed, and the decision

Inspection of the repository before any change:

| Store | Engine | Content | Keyed by |
|---|---|---|---|
| `backend/instance/history.db` | SQLite (stdlib `sqlite3`) | table `predictions` (confirmed results only, no photograph) | anonymous browser id (`X-Client-Id`) — explicitly "NOT authentication" |
| `backend/instance/feedback.db` | SQLite | "this prediction is wrong" submissions + append-only audit | anonymous browser id |
| `backend/rag_store/` | embedded Qdrant | reference photographs / knowledge-base vectors (read-only at run time) | — |
| `legacy_flask_app/` | SQLite (old Flask app, preserved, never started) | an older user table | — |

There was no account system, no session, no assistant storage.

**Decision: reuse SQLite and reuse the existing history database file.** No second database engine and no new database file were introduced: the account tables live in the *same file* as the anonymous history (`APP_DB`, defaulting to `HISTORY_DB`), evolved by numbered migrations. SQLite is appropriate for the current deployment (one backend process, a single machine, tens of thousands of rows). The schema uses nothing SQLite-specific that would block a later move to PostgreSQL except `PRAGMA`s and `INSERT … ` syntax shown below; the limits of this choice are in §9.

The anonymous tables (`predictions`, and `feedback.db`) are untouched, still serve the original API contract (`/api/history`, `/api/feedback` for guests) and are never shown to a signed-in user.

## 2. Schema (migration `0002_accounts_and_activity.sql`, amended by `0003` and `0004_credential_authentication.sql`)

*Authentication is username / email + password. Migration 0003 removed the phone columns; migration 0004 (2026-11-18) added `users.username` and `users.password_hash`, dropped `email_verified_at`, `otp_challenges` and the one-time-code rate-limit counters, and added `auth_sessions.persistent`. The listing below is the schema AFTER 0004; what happened to existing data is in `V7_CREDENTIAL_AUTHENTICATION.md` §8.*

All identifiers exposed to a client are random `uuid4` hex strings (cannot be enumerated). Every user-owned table references `users(id) ON DELETE CASCADE`.

```
users                  id PK, full_name, username UNIQUE (lower-case, 3-30 of [a-z0-9._-]), email UNIQUE (trimmed, lower-case, NOT verified),
                       password_hash (NULL or '$argon2id$...'), password_changed_at,
                       role ('user'|'admin'), status ('active'|'suspended'), created_at, updated_at, last_login_at
                       CHECK: an ACTIVE account has an email (NULL only for a suspended legacy phone-only account)
user_profiles          user_id PK→users, photo_file, language, country, state, district, farming_role, updated_at
user_preferred_crops   (user_id, crop) PK
user_preferences       user_id PK→users, theme, notifications, retain_images (default 0), updated_at
auth_sessions          id PK, user_id→users, token_hash UNIQUE (SHA-256 of the cookie), prev_token_hash, prev_valid_until,
                       created_at, last_seen_at, rotated_at, expires_at, idle_expires_at, auth_method (always 'password'), persistent (remember me), user_agent, revoked_at
rate_limit_events      (bucket, key, ts)   — key is an HMAC of the account id / typed identifier / client address; buckets login_fail_ip, login_fail_id, register_ip, reauth_fail_user
user_predictions       id PK, user_id→users, analysis_id, created_at, crop, disease, raw_label, is_healthy, status, tier,
                       fused_confidence, model_scores_json, processing_ms, filename, image_file, result_json
conversations          id PK, user_id→users, title, context_label, created_at, updated_at
messages               id PK, conversation_id→conversations, sender ('user'|'assistant'), text, created_at,
                       grounded, sources_json, meta_json
user_activity          id PK, user_id→users, event_type, created_at, details_json
audit_log              id PK, at, actor_user_id (no FK), action, target_type, target_id, outcome, ip_key, details_json
schema_migrations      version PK, name, checksum, applied_at
```

Indexes: `(user_id, created_at DESC)` on predictions and activity, `(user_id, crop)`, `(user_id, tier)`, `(user_id, updated_at DESC)` on conversations, `(conversation_id, id)` on messages, `(contact_hash, purpose, created_at)` and `(expires_at)` on challenges, `(bucket, key, ts)` on rate events, `(at DESC)` and `(actor_user_id, at DESC)` on the audit log. Unique constraints: `users.email` and `users.username` (both stored lower-case, enforced by CHECK, so case cannot create a twin), `auth_sessions.token_hash`.

CHECK constraints make invalid states unrepresentable (unknown role/status/tier/sender, an active user with no e-mail address, a non-normalised e-mail address or username, a non-Argon2 password hash, a fused confidence outside 0–1, an unknown farming role). These are exercised by `tests/test_db_migrations.py`.

Mapping to the requested entities: *Users* → `users`; *User profiles* → `user_profiles` + `user_preferred_crops`; *Prediction history* → `user_predictions` (crop, disease, individual model scores, fused confidence, tier, timestamp, processing duration, compact result metadata, optional retained image); *Assistant conversations / messages* → `conversations` / `messages` (sources stored exactly as retrieved; none are fabricated); *User activity* → `user_activity`; *Account preferences* → `user_preferences` (+ language, stored once in `user_profiles.language` and exposed in both views to avoid two sources of truth).

Single-model predictions (`POST /api/disease/predict`) are stored with tier `SINGLE_MODEL` and status `SINGLE_MODEL` — never as "Confirmed", because that path has no confirmation step.

`user_activity` (visible to the user, deleted with the account) and `audit_log` (security operations, **no foreign key**, no contact data, kept after an account is deleted) are separate on purpose.

## 3. Migrations

* Files: `backend/db/migrations/NNNN_name.sql`; runner `backend/db/migrate.py` (`python -m backend.db.migrate status|up`).
* Each file runs **inside one `BEGIN IMMEDIATE` transaction together with its bookkeeping row**; a failing migration leaves the database exactly as before (test: `test_a_failing_migration_rolls_back_completely`).
* The SHA-256 of every applied file is stored; editing an applied file is refused (`test_editing_an_applied_migration_is_refused`). History changes only by adding a new migration.
* `0001_baseline_anonymous_history.sql` is the pre-V7 schema (idempotent `CREATE TABLE IF NOT EXISTS predictions`), so an existing production database adopts the runner without any change to its data.
* Before applying anything to a database that already contains rows, the runner takes a consistent online snapshot (`backend/db/backup.py`, SQLite backup API) next to the database (`db_backups/`). Verified by `test_existing_anonymous_history_survives_the_migration_and_a_snapshot_is_taken`.
* Migrations run automatically at application start (`init_auth`) and after the `foreign_key_check` pragma is clean.

## 4. Transactions, concurrency, error handling

* Every write uses `Database.tx()` (`BEGIN IMMEDIATE … COMMIT`, rollback on any exception). WAL journal mode, `busy_timeout` 15 s, `foreign_keys=ON` on every connection.
* Account creation is one transaction: insert user + profile + preferences + preferred crops, create the first session, record the `registration` activity. Two simultaneous registrations with the same username or e-mail create **one** account (the UNIQUE constraints decide; `test_a_registration_race_cannot_create_two_accounts`).
* Failed sign-ins are counted in the database (`rate_limit_events`) under keyed hashes; the password is verified before any session row is written, and the session, `last_login_at` and the activity record are written in one transaction.
* API errors use the existing envelope (`{"success": false, "error": {"code", "message"}}`); unexpected errors return a generic message and are logged server-side without personal data.

## 5. Ownership and isolation

Every query that reads or changes user data has the user id **from the authenticated session** in its `WHERE` clause (`… WHERE id=? AND user_id=?`); a row owned by someone else behaves exactly like a missing row (404). Verified for predictions, retained photographs, conversations, messages, activity, profile photo, export, feedback (partition `user-<id>`, reserved so an anonymous caller cannot name it) in `tests/test_user_isolation.py` and `tests/test_auth_integration.py`. A test also enumerates every route under `/api/me/`, `/api/account/`, `/api/admin/` and the session routes and asserts each returns 401 without a session.

## 6. Files

| Data | Location | Handling |
|---|---|---|
| Profile photo | `<db folder>/user_files/avatars/<random>.jpg` | re-encoded to a 256 px square JPEG (EXIF/GPS dropped); served only by `GET /api/account/photo` to its owner |
| Retained analysis photograph | `<db folder>/user_files/images/<random>.jpg` | **only** if the account preference `retain_images` is on **and** the request asks for it; re-encoded (≤ 1024 px, metadata dropped); owner-only endpoint; deleted with the entry / account |

Without both conditions no photograph is written; the prediction metadata is kept regardless (`image_retained: false`, shown in the UI as "not kept").

## 7. Retention policy (implemented in `backend/auth/__init__.py:purge_expired`, run at start-up and via `python -m backend.auth.cli purge`)

| Data | Kept for |
|---|---|
| Sessions | until they expire (normal: idle 2 h / absolute 12 h; remember me: idle 7 d / absolute 30 d); revoked/expired rows 7 d |
| Rate-limit events | 2 days |
| User activity | 365 days (`PLANTIFY_ACTIVITY_RETENTION_DAYS`) |
| Audit log (no contact data) | 400 days (`PLANTIFY_AUDIT_RETENTION_DAYS`) |
| Predictions, conversations, photos | until the user removes them or deletes the account |
| Database snapshots | newest 14 |

## 8. Account deletion and data deletion

`POST /api/account/delete` needs the typed word `DELETE` **and** the current password (wrong guesses are throttled). In one transaction the user row is deleted (cascading to profile, preferences, crops, sessions, predictions, conversations, messages, activity); the avatar and every retained photograph file are then removed, and the per-account feedback partition is deleted. The audit log keeps a record with no name, username or address.

Limits: backups taken before a deletion still contain the data until they rotate out (14 snapshots); this is stated in the privacy notice (About page).

## 9. Backup strategy and known limits

* `python -m backend.db.backup [--dir …] [--keep 14]` — consistent online snapshot (also automatic before any migration of a populated database); `--restore <snapshot>` restores one (stack stopped). Round trip and retention are tested.
* Schedule it from the operating system (e.g. daily); snapshots contain personal data and need the live database's protection.
* Limits: SQLite allows one writer at a time (fine for one backend process; for several worker processes or high write volume move to PostgreSQL — the SQL is plain and the layer is isolated in `backend/db`, `backend/auth/*`, `backend/services/user_data.py`); no encryption at rest (use disk encryption); photographs are on the local disk, not object storage.
