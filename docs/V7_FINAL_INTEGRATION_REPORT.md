# V7 Premium — Final integration report

> **Amended 2026-11-18 (twice):** phone / SMS authentication was removed from the project scope, and then the e-mail one-time-code sign-in as well. Plantify now authenticates with **username / email + password (Argon2id) only** and sends no e-mail or SMS; see `V7_CREDENTIAL_AUTHENTICATION.md`. Statements below that describe one-time codes, e-mail delivery, a mobile-number option, a development mailbox, a second-contact recovery or a multi-step registration describe an earlier release; the lines that matter for the release have been corrected in place. Test counts in §4 are those of the 2026-11-17 release; the post-change counts are in `V7_CREDENTIAL_AUTHENTICATION.md` §11.

Date: 2026-11-17. Scope: premium UI, graph redesign, accounts with **username / email + password** sign-in (see `V7_CREDENTIAL_AUTHENTICATION.md`), user profiles, database + migrations, activity, personal dashboard/history/assistant history, administration, security, tests, documentation. Companion reports: `V7_PREMIUM_UI_REPORT.md`, `V7_AUTHENTICATION_REPORT.md`, `V7_DATABASE_ARCHITECTURE.md`, `V7_SECURITY_REPORT.md`, `V7_USER_ACTIVITY_REPORT.md`, `V7_GRAPH_REDESIGN_REPORT.md`.

## 1. Headline status (read this first)

| Item | Status |
|---|---|
| Premium redesign of all pages, responsive navigation, dark theme | **Done**, verified in a real browser at 1440 / 768 / 390 px |
| Confusion-matrix redesign (selector, one large matrix, axes, legend, tooltips, zoom/full screen, 3 mix-ups + expandable rest, evidence kinds separated) | **Done**, data unchanged (hash-verified) |
| Accounts: registration (full name, username, email, password), login by username or email, Argon2id hashing, brute-force limits, sessions, CSRF, profile / username / email / password changes, logout, deletion | **Done and tested**, re-run after the change (pytest, Vitest, real browser) — numbers in `V7_CREDENTIAL_AUTHENTICATION.md` §11 |
| One-time codes, e-mail delivery, SMTP / Brevo, phone / SMS | **Removed from the project** (code, configuration, endpoints, screens, tests, tables). Forgotten passwords are reset by the administrator (`cli set-password`); there is no automatic recovery |
| Database, migrations, user isolation, activity, history, assistant history | **Done and tested** (persistence, isolation, deletion, migration rollback) |
| ML models, weights, fusion, thresholds, tiers, class mapping, dataset, evaluation data | **Unchanged** — 1 150 hashed artefacts, 0 changed, 0 missing |
| Existing tests | **All still pass, none removed or weakened** (numbers in §4) |
| Older browser QA suites (179 checks) | **Not re-run** (they target the anonymous UI; the sign-in gate blocks them). Replaced for the covered flows by `premium_qa.mjs` |

## 2. Authentication method

Username / email + password, hashed with Argon2id (`argon2-cffi`, the only added dependency). No provider, no e-mail, no SMS, no one-time code. Details, security architecture and limitations: `V7_CREDENTIAL_AUTHENTICATION.md`. The delivery evidence table of the earlier release (SMTP / Twilio stand-ins) no longer applies: that code was removed.

## 3. Exact files

Modified (vs `backups/pre_v7_premium`): `backend/app.py`, `backend/config.py`, `backend/routes/analysis_routes.py`, `backend/routes/disease_routes.py`, `backend/routes/model_routes.py`, `backend/services/feedback_service.py` (adds `delete_for_client`), `frontend-react/src/{App.jsx, main.jsx, api/client.js, components/Navbar.jsx, pages/{About,Analysis,Assistant,Compare,Detect,History,Home,Results}.jsx, styles/app.css}`; docs `API_DOCUMENTATION.md`, `README.md` (appended sections).

New backend: `backend/db/{__init__,migrate,backup}.py`, `backend/db/migrations/{0001_baseline_anonymous_history,0002_accounts_and_activity,0003_email_only_authentication,0004_credential_authentication}.sql`, `backend/auth/{__init__,activity,cli,identity,passwords,security,sessions,users}.py`, `backend/routes/{account,admin,auth,me}_routes.py`, `backend/services/user_data.py`, `backend/.env.example`.

New front end: `src/Root.jsx`, `src/auth/AuthContext.jsx`, `src/constants.js`, `src/pages/{Admin,Auth,Dashboard,Landing,MyHistory,Profile,Settings}.jsx`, `src/components/{AuthParts,Avatar,Botanical,Charts,ConfusionExplorer,Icon,tier}.jsx`, `src/styles/premium.css`, `src/test/premium.test.jsx`, `qa/premium_qa.mjs`.

New tests: `tests/{auth_helpers,test_auth_credentials,test_auth_sessions,test_auth_secrecy,test_auth_integration,test_user_isolation,test_account_lifecycle,test_db_migrations}.py`.

Unchanged by design: everything under `ml/` (models, evaluation), `backend/analysis_config*.json`, `backend/model_registry.json`, `backend/services/{analysis,prediction,validation,...}_service.py`, the 489 pre-existing backend tests and 118 pre-existing front-end tests.

## 4. Test results

| Suite | Command | Result |
|---|---|---|
| Baseline before the work | `pytest tests` / `npx vitest run` | 489 passed (405 s) / 118 passed |
| **pytest, whole project** | `.venv-plantify/Scripts/python.exe -m pytest tests -q` | **575 passed** in 410.7 s (489 pre-existing + 86 new); 0 failed; log `ml/reports/v7/premium/final_pytest.txt` |
| of which new (accounts) | `tests/test_auth_*.py test_user_isolation.py test_account_lifecycle.py test_db_migrations.py` | **86 passed** |
| **Vitest** | `npx vitest run` | **142 passed** in 9 files (118 existing + 24 new) |
| **Production build** | `npm run build` | succeeds |
| **Real-browser premium flow** | `node qa/premium_qa.mjs …` | **72 / 72 checks passed**, 0 console errors, 0 HTTP 5xx (log `ml/reports/v7/premium/premium_qa_final.log`) |
| ML artefact hashes | `verify_hashes.py` against `ML_ARTIFACT_HASHES.sha256.txt` | 1 150 checked, 0 changed, 0 missing |

Test coverage requested in Phase 10:

* **Authentication**: registration and validation, duplicate username / email, password hashing, successful / incorrect / unknown-user login, brute-force and registration limits, session expiry (idle, absolute, remember me), logout, rotation, password change (other sessions signed out), username / email change, account deletion.
* **Database**: user creation, profile updates, prediction storage, assistant storage, activity, account deletion, migrations (fresh, idempotent, legacy data kept + snapshot, rollback on failure, tamper refusal, retention sweep, backup/restore, constraints, cascade).
* **Security**: A cannot reach B's records (predictions, photos, conversations, activity, avatar, export, feedback), every private route 401 unauthenticated, wrong passwords throttled, no secret in logs/audit/activity, CSRF, cross-origin refusal, admin separation, upload handling.
* **Frontend**: desktop/tablet/phone audits, navigation, graph selector and readability (hover tooltip with the right classes, full screen, three mix-ups), forms, loading/empty/error states (Vitest + browser).

## 5. Real-browser run (premium_qa.mjs)

Final run: **72 / 72**. Earlier runs of the same script on the same day found 64 / 69, 67 / 69 and 71 / 72; the differences were (a) test-script defects (a case-sensitive regex against CSS-uppercased text, a hover coordinate outside the viewport, a router-state side effect of reloading `/login`, a regex-escaping slip) and (b) **one real defect in the product, fixed**: the dashboard *Quick analysis* hand-over of the chosen photograph to the Detect page was wiped by React StrictMode's second effect pass in development. The same pass also fixed touch-target sizes flagged by the audit (auth logo link, conversation rename/delete buttons).

What the 72 checks cover (real Chromium-family browser, real backend, real models, sign-in through the real forms):

* **Signed-out**: landing shows real coverage numbers; private URLs redirect to sign-in; Models page is public with three evidence sections; login for an unknown address looks identical and **nothing is sent** to it.
* **Registration** (one form, no code step), the account created at once, personal dashboard (empty states, zero figures, no fake data); **login** with username and with email, generic failure, rate limiting.
* **Quick analysis** and the Camera page; **a real photograph analysed** with the evidence check (ViT-B/16 + MobileNetV2 + retrieval) and **saved to the user's own history**; history search with a distinct empty state; stored-result detail with the "no photograph stored" notice; image retention off by default, then enabled in Settings and offered per analysis.
* **Profile** edit saved, **profile photo** uploaded and shown; **assistant** answers with sources, conversation saved, reopened after reload, renamed.
* **Models page**: exactly one matrix at a time with three selector tabs; axis titles and legend; **hover shows both class names and "Mistake: 7"** for Corn Cercospora → Northern leaf blight and "Correct: n of N" on the diagonal; three mix-ups then an expandable remainder; MobileNetV2 and Custom CNN (archived) selectable; full screen opens and closes with `Escape`; the bar charts really draw their bars; laboratory results are labelled as such.
* **Dark theme** selected in Settings, applied immediately, survives a reload.
* **Change password, logout, login again** (old password refused, new one accepted, history persisted), remember me, show / hide password.
* **Tablet (768) and phone (390)**: no horizontal page scroll on seven pages each, menu opens with every destination, bottom tab bar present on the phone.
* **Forgot-password page** (administrator reset, no form), duplicate-username / email errors in the UI, **account deletion** (typed word + password), and the deleted account can no longer sign in.

Audit residue (30 page audits, no overflow, no broken images, one `h1` per page): the existing heat-map opacity slider is 32 px high; two dashboard list links were 25 px high in the dark-theme audit and received a padding fix afterwards (not re-run).

Screenshots: `docs/v7_premium_ui/shots/` (landing, register steps incl. wrong code, dashboard empty/filled/dark, detect, result, history + detail, settings, profile, assistant, models per matrix, full screen, dark, tablet 768, phone 390, recovery). Raw results: `docs/v7_premium_ui/premium_qa_results.json`. The QA backend ran against a scratch database (`PLANTIFY_HISTORY_DB`), not the project's `backend/instance/` files.

## 6. API endpoints added

| Method | Path | Guard |
|---|---|---|
| POST | `/api/auth/register` (creates the account and the session) | public (rate-limited) |
| POST | `/api/auth/login` | public (failed attempts rate-limited) |
| GET | `/api/auth/me` | public (returns `authenticated: false` when signed out) |
| POST | `/api/auth/logout` | public/session |
| POST | `/api/auth/logout-all`, `/api/auth/session/refresh` | session + CSRF |
| GET | `/api/auth/sessions` | session |
| GET, PATCH | `/api/account/profile`, `/api/account/preferences` | session (+CSRF on PATCH) |
| PUT, DELETE, GET | `/api/account/photo` | session |
| PATCH | `/api/account/identity` | session + CSRF + current password |
| POST | `/api/account/password` | session + CSRF + current password |
| POST | `/api/account/delete` | session + CSRF + current password + typed `DELETE` |
| GET | `/api/account/export`, `/api/account/options` | session |
| GET | `/api/me/dashboard`, `/api/me/activity` | session |
| GET, DELETE | `/api/me/predictions` (list/clear), `/api/me/predictions/<id>`, GET `/<id>/image` | session, owner only |
| GET, POST | `/api/me/conversations`; GET/PATCH/DELETE `/<id>`; POST `/<id>/messages` | session, owner only |
| GET | `/api/admin/overview`, `/users`, `/audit`; POST `/api/admin/users/<id>/status` | role `admin` |
| GET | `/api/model/confusion-matrix-data/<eval>` | public, read-only |

Changed behaviour: analysis/predict save to the signed-in user's own history; feedback is partitioned per account; CORS allows credentials, `PUT`/`PATCH` and `X-CSRF-Token`; `PLANTIFY_REQUIRE_AUTH` (default on in production). All pre-existing endpoints keep their contracts.

## 6b. Database schema and migration details

See `V7_DATABASE_ARCHITECTURE.md` (full schema, indexes, constraints, retention, backup, deletion). Migrations `0001` (baseline, idempotent), `0002` (accounts, sessions, predictions, conversations, messages, activity, audit), `0003` (phone removed) and `0004` (credential authentication: username + Argon2id password hash; the one-time-code tables removed without deleting any user data) apply automatically at start, inside transactions, with a pre-migration snapshot when the database holds data.

## 7. Security findings

Full table in `V7_SECURITY_REPORT.md` §3. Summary: four items found/addressed during the work (reserved `user-` namespace, rotation grace, open-redirect hardening, Windows file-handle observation); open items — real delivery untested (high for production), no CSP/HSTS from the API (serve the built UI behind a proxy that sets them), no rate limit on the analysis endpoints, `react-router` 6 advisories (upgrade needs a breaking change), SQLite not encrypted at rest.

## 8. Known limitations

1. No automatic password recovery (no e-mail is sent): the administrator resets passwords; e-mail addresses are unverified. 2. Accounts from the one-time-code era have no password until the administrator sets one. 3. Interface language is English only (the language is stored). 4. Notifications preference is stored; no notification is sent. 5. SQLite = one writer; move to PostgreSQL for multi-process deployments. 6. The anonymous guest history is separate and cannot be claimed by an account. 7. Older browser QA suites need an authenticated-session update before they can be re-run. 8. The heat-map opacity slider and chart labels at the smallest matrix zoom are small. 9. No admin UI for promoting administrators (CLI only, by design). 10. The privacy text needs legal review before public launch.

## 9. How to run it

`start_plantify.bat` as before (the launcher is unchanged); nothing needs configuring for local use. Install the new dependency once: `pip install -r backend/requirements.txt` (`argon2-cffi`). First administrator: register, then `python -m backend.auth.cli make-admin --username …`. Forgotten password: `python -m backend.auth.cli set-password --username …`.
