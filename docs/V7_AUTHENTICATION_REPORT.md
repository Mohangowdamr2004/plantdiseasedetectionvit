# V7 Premium — Authentication report (username / email + password)

> **Updated 2026-11-18.** Authentication is **username / email + password** (Argon2id). The one-time-code (OTP) sign-in, e-mail delivery, SMTP / Brevo configuration, phone / SMS authentication and every verification step of the earlier releases were **removed from the project**. The complete description (registration, login, password security, profile maintenance, password change, recovery limitations, database migration, security architecture, tests, limitations) is **`V7_CREDENTIAL_AUTHENTICATION.md`**; this file is only a status summary and a map of the evidence.

## 0. Status

| Claim | Status |
|---|---|
| Registration (full name, username, email, password, confirmation), login by username or email, generic failures, brute-force limits, sessions with optional "remember me", logout, profile editing, username / email change, password change with session invalidation, account deletion, user isolation, migration of existing accounts | **Implemented and tested** (pytest, Vitest and a real-browser run; counts in `V7_CREDENTIAL_AUTHENTICATION.md` §11) |
| Passwords stored only as salted Argon2id hashes; no plaintext anywhere (database CHECK, logs, audit, exports) | **Implemented and tested** |
| Automatic password recovery | **Does not exist, by design.** Plantify sends no e-mail; the administrator resets passwords with `python -m backend.auth.cli set-password` (stated on `/recover`) |
| E-mail delivery of any kind | **Removed.** Nothing in the product sends e-mail or SMS, so there is nothing to configure or verify |

## 1. Flows (summary)

* **Register:** `/register` → one form → `POST /api/auth/register` → account + session at once → dashboard.
* **Sign in:** `/login` → username or email + password (+ optional Remember me) → `POST /api/auth/login` → dashboard. Failures are generic and rate-limited.
* **Settings:** change username / email (current password required), change password (current password required; other devices signed out), delete account (typed word + password), export data, sessions.
* **Forgot password:** ask the administrator (`/recover` explains it).

## 2. Evidence

`tests/test_auth_credentials.py` (registration, validation, uniqueness, hashing, login, enumeration, brute-force limits, removed OTP endpoints), `test_auth_sessions.py` (cookies, CSRF, expiry, rotation, remember me, logout), `test_account_lifecycle.py` (profile, identity change, password change, deletion, export, persistence), `test_auth_secrecy.py` (no secret in logs / audit / activity / errors, SQL-injection payloads, configuration hygiene, repository scan for the removed OTP / SMTP surface), `test_user_isolation.py`, `test_auth_integration.py` (real app factory), `test_db_migrations.py` (0003 / 0004 on legacy data, rollback by snapshot, operator tools); Vitest `src/test/premium.test.jsx`; real-browser `frontend-react/qa/premium_qa.mjs` (results `docs/v7_premium_ui/premium_qa_results.json`, screenshots `docs/v7_premium_ui/shots/`).

## 3. What was removed

`backend/auth/{otp,delivery,dev_sink,contacts}.py`, the SMTP / OTP / Twilio configuration and `.env.example` entries, `GET /api/auth/methods`, `POST /api/auth/{register,login}/{start,verify}`, `POST /api/auth/register/complete`, `POST /api/account/delete/{start,confirm}`, `POST /api/account/contacts/*`, the OTP, registration-stepper, country-code and "verified contacts" front-end components, their tests, and the `otp_challenges` / `signup_tokens` tables (migrations 0003 / 0004 — no user data was deleted).
