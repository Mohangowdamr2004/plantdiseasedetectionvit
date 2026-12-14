# V7 Premium — Security report

Scope: the new account system, the personal-data APIs, the administration API and the front-end session handling. The ML pipeline, models, thresholds, tiers and evaluation data were not touched (hash check in `docs/V7_FINAL_INTEGRATION_REPORT.md`). This is an engineering review with automated tests, **not** an independent penetration test.

## 1. Architecture of access control

```
request ─► load_session (before_request, every /api/ call)
            1. unsafe method + Origin header → must be this site or PLANTIFY_CORS_ORIGINS   (else 403 origin_not_allowed)
            2. session cookie → SHA-256 → auth_sessions row (not revoked, not expired, not idle-expired) → g.user, g.session
               user.status != active → cookie cleared, treated as signed out
            3. unsafe method + valid session → header X-CSRF-Token must equal HMAC(secret, session id) (else 403 csrf_failed)
            4. rotated cookie value re-issued
        ─► route:  @login_required (401)  /  @admin_required (403 + audit record)
        ─► query:  every statement filters by the SESSION's user id
```

Roles: `user` (default) and `admin`. **No API grants or changes a role.** An administrator is created only from the command line on the server (`python -m backend.auth.cli make-admin --username …`, audit-logged) for an account that already exists; profile/preferences endpoints ignore a `role` field (tested). Administrators see aggregate counts, a masked user list (initial of the name, masked contact) and the audit log; they **cannot** read any user's predictions, conversations, photographs or full contact details through any endpoint, and cannot suspend another administrator or themselves.

## 2. Threats considered, mitigations, evidence

| # | Threat | Mitigation | Evidence |
|---|---|---|---|
| T1 | User A reads/changes/deletes User B's records | ownership in every SQL `WHERE`; foreign ids behave as missing (404); no endpoint takes a user id from the client except the admin status route | `test_user_isolation.py` (predictions, photos, conversations incl. rename/delete/post, activity, avatar, dashboard figures, export), `test_auth_integration::test_feedback_is_partitioned_per_account…` |
| T2 | Unauthenticated access to private APIs | `@login_required` on every route under `/api/me`, `/api/account`, `/api/admin`, session routes | `test_every_private_route_requires_a_session` enumerates the URL map (≥ 30 method/route pairs) |
| T3 | Privilege escalation to admin | role changes only via CLI; mass-assignment attempts ignored; denied attempts audited | `test_admin_is_separate_from_normal_users` |
| T4 | Password guessing (brute force) | Argon2id (64 MiB, 3 passes) makes each guess expensive; **8 failed sign-ins / 15 min per account** (username and e-mail share the budget), 30 / 15 min per client address; correct passwords are refused while a limit is active; counters stored as keyed hashes in the database | `test_repeated_failures_for_one_account_are_blocked…`, `test_the_per_address_limit_blocks_password_spraying…`, `test_the_failure_window_expires`, `test_the_limiter_stores_hashed_identifiers…` |
| T5 | Credential stuffing / registration abuse | registrations limited to 10 / hour / client address; password policy (≥ 10 characters, common-password list, not built from the username / e-mail); duplicate checks are case-insensitive and enforced by the database | `test_registration_is_rate_limited_per_client_address`, `test_every_field_is_validated…`, `test_a_registration_race_cannot_create_two_accounts` |
| T6 | Stolen database / backups | passwords only as salted Argon2id hashes (the database itself rejects any other form); no plaintext, reversible secret or e-mail code exists; session cookies stored as SHA-256 | `test_passwords_are_hashed_with_argon2id_salted_and_verifiable`, `test_the_database_refuses_a_plaintext_password`, `test_the_response_and_everything_stored_never_contain_the_password…` |
| T6b | Stolen session used to take over the account | changing username / e-mail / password and deleting the account all need the **current password** (5 wrong guesses / 15 min / account); a password change signs every other device out and re-keys this session | `test_changing_the_username_and_email_needs_the_current_password…`, `test_wrong_current_passwords_are_throttled_per_account`, `test_changing_the_password_signs_every_other_device_out…` |
| T7 | Account enumeration at sign-in | every failure (unknown user, wrong password, suspended, no password yet, malformed input) returns the identical `401` body, and unknown / passwordless / suspended accounts burn the same Argon2 work (exactly one verification in every case). **Registration necessarily says a username / e-mail is taken** (rate-limited; accepted trade-off) | `test_every_kind_of_failure_gets_the_identical_generic_answer`, `test_every_login_takes_a_comparable_amount_of_hashing_work…` |
| T8 | CSRF / login CSRF | CSRF token on every unsafe request with a session; Origin allow-list on all unsafe API requests; `SameSite=Lax` cookie; CORS credentials only for the configured origin | `test_auth_sessions.py`, `test_cors_allows_credentials…` |
| T9 | Session theft / fixation | opaque 256-bit value, `HttpOnly`, `Secure` in production, hash-only storage, new value at every login, rotation every 15 min (old value dead after 60 s), server-side revoke, normal sign-in = browser-session cookie, idle 2 h / absolute 12 h; "remember me" (opt-in) = persistent cookie, idle 7 d / absolute 30 d | `test_session_*`, `test_cookie_value_rotates…`, `test_logout_revokes…` |
| T10 | Secrets in logs / responses | passwords, hashes, cookies and CSRF tokens are never logged; a redaction filter masks e-mail addresses, `plantify_session=` values, Argon2 hashes and `password=…` values if they ever reach a log record; activity details drop credential-looking keys; error bodies are generic | `test_no_password_hash_cookie_or_address_appears_in_logs_audit_or_activity` (DEBUG capture over register / failed login / login / identity change / password change), `test_redacting_filter…`, `test_api_error_bodies_never_echo_secrets_or_internals` |
| T11 | Hard-coded credentials | no credential in the source; deployment settings from environment / `backend/.env` (git-ignored; there are no mail credentials any more); `PLANTIFY_SECRET_KEY` mandatory in production | `test_no_credential_is_hardcoded_in_the_source`, existing `resolve_secret_key` |
| T12 | Malicious uploads (profile photo, retained photo) | size cap, format whitelist (JPEG/PNG/WebP), decompression-bomb guard, re-encode to a new JPEG (metadata dropped), random server-chosen file name, owner-only serving | `test_profile_photo_is_private_and_reencoded`, `test_retained_photographs_are_owner_only…` |
| T13 | SQL injection | parameterised queries only; the few dynamic identifiers (`ORDER BY` column) come from fixed whitelists | review of every `execute` in `backend/auth`, `backend/services/user_data.py`; injection payloads through login, registration, identity change and profile (`test_sql_injection_payloads_are_treated_as_plain_data`); LIKE wildcards escaped (`test_history_search_…`) |
| T14 | XSS | React renders text nodes; the assistant's `RichText` never injects HTML (existing test); user-supplied names rejected if they contain `<`/`>` | `test_every_field_is_validated…`, existing widget tests |
| T15 | Open redirect after sign-in | only plain in-app paths accepted for the "return to" location | `return-to path after sign-in` (Vitest) |
| T16 | Data left behind after deletion | cascade + file removal + feedback partition removal; audit record without name, username or address; deletion needs the password | `test_account_deletion_…` |
| T17 | Rate-limit bypass by spoofed `X-Forwarded-For` | the header is ignored unless `PLANTIFY_TRUSTED_PROXIES` is set | design; `ProxyFix` only when configured |

## 3. Security findings (from this review)

Found and fixed, or addressed by design, during the work:

1. **Anonymous callers could have named an account's feedback partition** (the guest `X-Client-Id` header is free text and the signed-in partition is `user-<id>`). Fixed: the `user-` namespace is reserved; anonymous requests using it get `400`, signed-in requests ignore the header. Test added.
2. **Session rotation race** (parallel requests during cookie rotation would otherwise log the user out). Addressed by design with a 60-second grace for the previous value, then it is dead (tested both sides).
3. **Windows keeps a served file open**, so deleting a photograph while it is being downloaded could leave the file behind. Observed in a test; deletion is best-effort and the file is private. (Production servers close the file after the response; noted, not a data exposure.)
4. A front-end "return to" value from router state could, in principle, hit React Router's backslash open-redirect advisories. Hardened with a strict allow-list (above).

Open (not fixed), ordered by importance:

| Severity | Finding | Recommendation |
|---|---|---|
| Medium | **No automatic password recovery** (Plantify sends no e-mail): a forgotten password needs the administrator (`cli set-password`), who must check identity out of band; e-mail addresses are unverified | by design; add verified-email reset only if a mail service is introduced |
| Medium | Account lock-out: 8 failed sign-ins / 15 min block that account's sign-in (also for its owner) for up to 15 min, so a known username can be annoyed | accept; tune `PLANTIFY_LOGIN_FAILS_PER_15MIN_ID` |
| Medium | The API sends no `Content-Security-Policy`/HSTS (it serves JSON only). The built front end must be served by a web server that sets CSP, HSTS and `X-Frame-Options`, and runs over HTTPS | configure at the reverse proxy |
| Medium | Analysis endpoints (`/api/disease/*`) have no rate limit of their own; in development they stay open to anonymous callers (production default requires sign-in) | add per-user limits if exposed publicly |
| Medium | `npm audit`: 2 moderate advisories in `react-router` 6.x (production dependency) and several in dev-only tooling (vite/esbuild/vitest/tinypool, including ones rated critical that affect the **development** server only). Upgrading react-router to v7 is a breaking change and was not attempted | upgrade in a separate, tested change; never expose the Vite dev server |
| Low | SQLite file is not encrypted at rest; snapshots contain personal data | disk encryption, restrict snapshot access |
| Low | Passwords are a single factor, and strength is length + a short common-password list, not the full breach corpus | accept, or add TOTP / a breached-password check later |
| Low | Guest (anonymous) endpoints remain for API compatibility and are keyed by a client-chosen id ("NOT authentication", as documented before) | disable by requiring sign-in in production (default) |
| Low | Rate limits are per network address: many users behind one NAT share them | tune limits for the deployment |

## 4. Audit logging

`audit_log` records: `otp_requested`, `otp_verified`, `otp_verify_failed`, `otp_rate_limited`, `otp_delivery_failed`, `account_created`, `login`, `logout`, `account_delete_requested`, `account_deleted`, `admin_access_denied`, `admin_set_status`, `cli_make_admin` / `cli_revoke_admin`. Fields: time, actor id, action, target, outcome, an HMAC of the client address (not the address), and non-sensitive details (channel, purpose, counts). It holds **no** contact, code, cookie or token and survives account deletion (retention 400 days).

## 5. Secure file handling and configuration

Described in `V7_DATABASE_ARCHITECTURE.md` §6; configuration table in `V7_AUTHENTICATION_REPORT.md` §3 and `backend/.env.example`.

## 6. What this report does not claim

No penetration test, no formal verification, no compliance certification (GDPR / India DPDP). The privacy text on the About page describes what the software actually does; legal review is needed before public launch.
