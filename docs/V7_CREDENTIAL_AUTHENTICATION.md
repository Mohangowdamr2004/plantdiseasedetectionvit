# V7 — Credential authentication (username / email + password)

Date: 2026-11-18. **Plantify signs people in with a username (or e-mail address) and a password. That is the only method.** The one-time-code (OTP) sign-in, e-mail delivery, SMTP / Brevo configuration, the development mailbox, phone / SMS authentication and every verification step were **removed from the project** (they are described only in the history of the schema, `backups/pre_v7_credential_auth/` and the migrations). This document is authoritative; `V7_AUTHENTICATION_REPORT.md` is a short pointer to it.

## 1. Registration

`/register` asks for **full name, username, email address, password, confirm password** — nothing else. `POST /api/auth/register` validates every field, creates the account **immediately** and signs the user in (`201`). No code, no e-mail, no phone number, no verification step.

| Field | Rule (server-side; the form repeats them for convenience) |
|---|---|
| Full name | 1–100 characters, no control characters or `<` `>` |
| Username | 3–30 characters: letters, digits, `.`, `_`, `-`; starts with a letter or digit; no `..`, no trailing `.`/`-`; stored **lower-case** (so `Asha` and `asha` are the same name); a short reserved list (`admin`, `root`, `support`, `plantify` …) is refused. **Unique.** |
| Email | normalised (trimmed, lower-case), ≤ 254 characters, valid shape. **Unique.** It is a contact address only: it is **not verified** and Plantify sends no e-mail |
| Password | 10–128 characters, not a well-known password (a built-in list of the obvious ones), not made up mostly of the username / e-mail name, not all digits or fewer than 4 distinct characters. Length is favoured over composition rules (NIST SP 800-63B) |
| Confirm password | must equal the password |

Duplicate username → `409 username_taken`, duplicate email → `409 email_taken`, each naming the field. This **does reveal** whether a username / address is taken — unavoidable when registration must tell the user why it failed; it is rate-limited (§4). Both constraints are also enforced by the database (§6), so two simultaneous registrations cannot create two accounts.

## 2. Login

`/login` (`POST /api/auth/login {identifier, password, remember?}`): the identifier is a username or an e-mail address in any letter case; the password is case-sensitive. The form has a **show / hide password** button and a **Remember me** option.

* **Generic failure.** Unknown user, wrong password, suspended account, an account that has no password yet, an empty or oversized value — all return the *same* `401 invalid_credentials` / "Incorrect username/email or password." Unknown, passwordless and suspended accounts are checked against a decoy Argon2 hash so the response time does not reveal which case it was (tested: exactly one Argon2 verification in every case).
* **Sessions.** A normal sign-in sets a *browser-session* cookie (gone when the browser closes) and lasts at most **12 h** (**2 h** idle). **Remember me** sets a *persistent* cookie lasting at most **30 days** (**7 days** idle) and is meant for a device you trust; it is off by default and the form says so. In both cases the cookie is an opaque 256-bit value, `HttpOnly`, `SameSite=Lax`, `Secure` in production; only its SHA-256 is stored; it is rotated every 15 minutes of use (the previous value works for 60 s for parallel requests and is then dead). Every unsafe request with a session also needs the per-session CSRF token and an allowed `Origin`.
* **Logout** revokes the session on the server (a copied cookie is useless afterwards). *Sign out all other devices* is in Settings.

## 3. Password security

* **Argon2id** (`argon2-cffi`, the only new dependency): 64 MiB, 3 passes, 4 lanes (argon2-cffi's defaults = the RFC 9106 low-memory profile), a random salt per password, parameters stored inside every hash. If the parameters are raised later (`PLANTIFY_PASSWORD_*`), each hash is upgraded at the user's next sign-in (tested).
* The plaintext exists only in the request and in memory while hashing. It is never stored, logged, audited, returned or put in the activity timeline; the browser clears the password fields after each attempt. The database itself **rejects** a `password_hash` that is not an Argon2id string (`CHECK … LIKE '$argon2id$%'`), so a plaintext value cannot be stored even by a bug. Exports and the admin list never include the hash.
* A log filter additionally masks Argon2 hashes, `password=…` values, e-mail addresses and session cookies if they ever reached a log record (defence in depth; tested with DEBUG logging over a full register / login / change / delete cycle).
* The test suite uses deliberately cheap Argon2 parameters (a *test* setting only; a test asserts the product default is the strong profile).

## 4. Brute-force and abuse limits

| Limit | Default | Scope |
|---|---|---|
| Failed sign-ins | 8 per 15 min | **per account** (the username and the e-mail form of one account share the budget); unknown identifiers get an equivalent budget keyed on the typed value, so the limit reveals nothing |
| Failed sign-ins | 30 per 15 min | per client address (stops password spraying across many accounts) |
| Registrations | 10 per hour | per client address (also slows username / e-mail probing) |
| Wrong "current password" (change username/email/password, delete account) | 5 per 15 min | per account (a stolen session cannot be used to guess the password) |

Over a limit the API answers `429` with `Retry-After`, **even for the correct password**, and the UI says so. Counters are stored in the database (they survive restarts) under keyed hashes of the identifier / address, never the raw values. Successful sign-ins are not counted. Known trade-off: the per-account limit lets someone who knows a username lock that account for up to 15 minutes; the alternative (no limit) is worse. Behind a reverse proxy set `PLANTIFY_TRUSTED_PROXIES`, otherwise everyone shares the proxy's address.

## 5. Profile maintenance

| Field | Where |
|---|---|
| Full name, preferred language, farming role, preferred crops, country / state / district (optional) | **Profile** — `PATCH /api/account/profile` |
| Profile photo (optional) | **Profile** — re-encoded to a 256 px JPEG, metadata stripped, owner-only |
| Username, email | **Settings → Username and email** — `PATCH /api/account/identity`, **needs the current password**, uniqueness checked case-insensitively |
| Password | **Settings → Change password** — `POST /api/account/password` |
| Account creation date | shown as "Member since" |
| Theme, image-retention, language preference | **Settings** |
| Delete the account | **Settings → Delete my account** — `POST /api/account/delete` |

The profile endpoint **ignores** `username`, `email`, `password_hash`, `role` and `status` (mass-assignment test): credentials change only through the two re-authenticated endpoints.

## 6. Changing the password, and deleting the account

* **Change password:** the current password is required and re-checked on the server (wrong → `403 wrong_password`, counted against the limit); the new password must pass the strength policy, differ from the current one and match its confirmation. On success every **other** session is revoked (other devices are signed out), the current session continues with a **fresh cookie value**, and the activity / audit logs record the event (no password). The response states how many devices were signed out.
* **Delete the account:** needs the typed word `DELETE` **and** the current password. One transaction removes the profile, preferences, crops, sessions, predictions, conversations, messages, activity and feedback partition; the profile photo and retained photographs are deleted from disk; a short audit record with no name, address or username remains. Deleting only ever affects the caller (tested, including a body that names someone else).

## 7. Account recovery — the limitation (no fake recovery)

Plantify sends **no e-mail and no text message**, so it **cannot** offer a "reset link". There is deliberately no recovery form. A user who forgets the password contacts the administrator, who — after checking the person's identity out of band — runs

```
python -m backend.auth.cli set-password --username <name>     # (or --email / --user-id); the new password is typed hidden, twice
```

The policy applies to administrators too, every session of the account is revoked, and the action is audited (never the password). The user then changes the password in Settings. The `/recover` page ("Forgot your password?") says exactly this. The same command is how **accounts migrated from the one-time-code era** (which have no password) are given access (§8). There is no self-service claim for them: with unverified e-mail addresses, anyone knowing an address could otherwise take the account over.

Other operator commands: `make-admin` / `revoke-admin` (`--username` or `--email`; administrators exist only this way), `legacy-accounts`, `attach-email`, `purge-legacy`, `purge`, `stats`.

## 8. Database migration `0004_credential_authentication.sql`

Inspected first: the live `backend/instance/history.db` held **0 user accounts** (and 250 anonymous history rows, which this migration does not touch), so no real account could be affected; the migration is nevertheless built and tested for the general case. A copy of the database from before this change is in `backups/pre_v7_credential_auth/db/`, and the runner takes an automatic snapshot (`backend/instance/db_backups/`) before applying a migration to a database that holds data.

Method (same as 0003): `users` and `auth_sessions` are rebuilt with foreign keys off, in **one transaction**, and `PRAGMA foreign_key_check` must be empty before commit or everything rolls back (tested).

| Existing data | Result |
|---|---|
| Every user row, and everything they own (profile, preferences, crops, predictions, history, conversations, messages, activity, audit) | **kept**, row for row (tested with counts and values) |
| `username` | new, unique, lower-case; existing accounts get `user_` + the first 16 characters of their random id; they can rename themselves after signing in |
| `password_hash` | new; **NULL** for every existing account (they never had one). Such an account cannot sign in until an administrator runs `set-password` (§7); the login answer is the same generic one |
| `email` | kept (trimmed, lower-case, unique); `email_verified_at` dropped (verification no longer exists) |
| Suspended phone-only accounts from 0003 (no e-mail) | kept, still suspended; `attach-email` / `purge-legacy` as before |
| Sessions | not carried over (created by the removed mechanism); everybody signs in again |
| `otp_challenges` table; one-time-code rate-limit counters | dropped / deleted (≤ 10-minute transient data) |
| Anonymous history, feedback database, audit and activity history | untouched |

Database-level guarantees afterwards: `username` UNIQUE, lower-case, 3–30 characters of `[a-z0-9._-]`; `email` UNIQUE, trimmed, lower-case; an *active* account has an email; `password_hash` is NULL or an `$argon2id$` string; sessions have `auth_method='password'` and a `persistent` flag. A test compares a fresh install with an upgraded one (identical schema).

**Rollback:** the way back is the pre-migration snapshot — `python -m backend.db.backup --restore <snapshot>` with the stack stopped — which brings back the one-time-code schema and every row, and leaves 0004 pending again (tested). Migrations are forward-only SQL by design; the *code* of the one-time-code system is also kept in `backups/pre_v7_credential_auth/` for completeness.

## 9. Security architecture (summary)

Argon2id hashing · generic failures with constant hashing work · per-account / per-address / registration / re-authentication throttles (hashed keys, database-backed) · server-side sessions with hash-only storage, rotation, idle and absolute expiry, remember-me as an explicit opt-in, revocation on logout / password change / password reset / suspension · CSRF token + `Origin` allow-list · re-authentication (current password) for every credential change and for deletion · ownership checks in every query (users cannot read or change each other's data — `test_user_isolation.py`) · parameterised SQL only (plus an injection test over login and registration) · length caps before hashing · no secrets in logs, audit rows, activity, error bodies, API responses or exports · no password, hash or session value in the front end beyond the field being typed. Residual risks are listed in `V7_SECURITY_REPORT.md`.

## 10. Environment

`backend/.env.example` now holds only deployment settings (`PLANTIFY_ENV`, `PLANTIFY_SECRET_KEY`, `PLANTIFY_COOKIE_SECURE`, `PLANTIFY_CORS_ORIGINS`, optional proxy / limit / session / Argon2 tuning). **There is no SMTP, e-mail, SMS or Twilio setting anywhere.** `PLANTIFY_SECRET_KEY` (64+ random characters; required in production) keys the CSRF and rate-limit hashes. Dependencies: `argon2-cffi` added; nothing was removed from `requirements.txt` (the SMTP client was the standard library).

## 11. Testing

```
.venv-plantify/Scripts/python.exe -m pytest tests -q          # backend, migrations, authentication, isolation (the ML tests are part of the same run)
cd frontend-react && npx vitest run                            # front end
cd frontend-react && npm run build                             # production build
node qa/premium_qa.mjs <abs-out-dir> <abs-repo-root> http://localhost:5173    # real browser, real backend (needs `python -m backend.app` and Vite running)
```

All run on 2026-11-18 on the final code. Logs: `ml/reports/v7/credential_auth/`.

| Suite | Command | Result |
|---|---|---|
| Before this change (e-mail OTP release) | — | pytest 624, Vitest 149, browser 75/75 |
| **pytest, whole project** (ML + API + authentication + migrations) | `.venv-plantify/Scripts/python.exe -m pytest tests -q` | **639 passed, 0 failed, 0 errors** in 424 s (`pytest_final.txt`) |
| of which authentication / accounts | `test_auth_credentials` (68), `test_auth_sessions`, `test_account_lifecycle`, `test_auth_secrecy`, `test_user_isolation`, `test_auth_integration`, `test_db_migrations` (22) | included above |
| **Vitest** | `npx vitest run` | **155 passed**, 9 files (`premium.test.jsx`: 37) |
| **Production build** | `npm run build` | succeeds |
| **Real-browser flow** | `node qa/premium_qa.mjs …` (real backend, real models) | **84 / 84 checks passed**, 0 console / HTTP-5xx errors (`premium_qa_final.log`; `docs/v7_premium_ui/premium_qa_results.json`). Covers registration (validation, taken username / e-mail) → login (username, e-mail, remember me, show / hide, generic failure, rate limit) → dashboard → plant detection → result → assistant → history → profile → settings → **change password** → logout → **login again** (old password refused) → forgot-password page → account deletion (wrong password refused) → deleted account cannot sign in; 768 / 390 px layouts |
| Release-QA auth sweep | `PHASES=auth,public WIDTHS=390,1440 node qa/release_qa.mjs …` (light + dark) | 4 / 4 checks, 40 page states, 0 unexpected network errors (the 82 "unexpected console" lines are React Router future-flag notices of the dev server; 4 are the deliberate wrong-password 401s). The other phases of that suite (analysis / result / theme) were **not** re-run |
| Migration 0004 | unit tests on legacy databases, plus `python -m backend.db.migrate up` on the live `backend/instance/history.db` | applied with a snapshot; integrity ok, foreign-key check empty, 250 anonymous history rows kept, 0 users existed |
| **ML artefacts** | `sha256sum -c` against `backups/pre_v7_premium/ML_ARTIFACT_HASHES.sha256.txt` | **1 150 checked, 0 changed, 0 missing** (before and after; `ml_artifact_hash_check.txt`) |

Requested areas and where they are tested: registration, duplicate username, duplicate email, successful login, incorrect password, invalid username, password hashing (`test_auth_credentials`); password change, profile update, username update, email update, account deletion, persistence (`test_account_lifecycle`); logout, session expiration, remember me (`test_auth_sessions`); rate limiting (`test_auth_credentials`, `test_account_lifecycle`); user data isolation (`test_user_isolation`, `test_auth_integration`); existing-user migration and legacy accounts (`test_db_migrations`); no secrets in logs, SQL injection (`test_auth_secrecy`). The OTP / SMTP / SMS tests were deleted together with the functionality, and a repository scan test (`test_no_otp_smtp_brevo_twilio_sms_or_phone_authentication_remains_in_the_product_code`) fails if any of it returns. The test suite is pinned to development defaults in `tests/conftest.py`, so a developer's local `backend/.env` can no longer break it.

## 12. Known limitations

1. **No automatic password recovery** (§7): the administrator resets passwords. This is a consequence of sending no e-mail, not an omission.
2. **E-mail addresses are unverified**: a typo or someone else's address is accepted; it is a contact field only and no function depends on it being real.
3. **Existing (one-time-code era) accounts need an administrator** to set their first password (§8). None exist in the current database.
4. Registration reveals whether a username / e-mail is taken (needed to report the error); it is rate-limited, not hidden.
5. A per-account lockout (8 failures / 15 min) can be used to annoy a known account for up to 15 minutes.
6. Password strength uses length plus a short built-in list of common passwords, not the full corpus of breached passwords (no network call is made by design).
7. No second factor, no "log in with Google"; no password-reuse history; no forced periodic rotation (NIST advises against it).
8. Behind a reverse proxy set `PLANTIFY_TRUSTED_PROXIES` for correct per-address limits; serve over HTTPS with `PLANTIFY_COOKIE_SECURE=1` (the production default).
9. SQLite is one writer and unencrypted at rest; the privacy text needs legal review before public launch; the older browser suites that assume the anonymous UI (`browser_qa*.mjs`) were not re-run.
