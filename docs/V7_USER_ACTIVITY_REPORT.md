# V7 Premium — User activity, history, assistant history and dashboard

## 1. What is recorded, and where

**Timeline events** (`user_activity`, shown on the dashboard, deleted with the account). A fixed whitelist in `backend/auth/activity.py`; an unknown event name raises.

| Event | Recorded by | Details kept (non-sensitive only) |
|---|---|---|
| `password_change` | the password was changed | number of other sessions signed out |
| `identity_update` | username and / or email changed | which fields (not the values) |
| `registration` | account creation (same transaction) | method (`password`) |
| `login` | sign-in | channel |
| `logout` | sign-out | — |
| `profile_update` | `PATCH /api/account/profile` | names of the fields changed |
| `photo_update` | profile photo set / removed | `set` / `removed` |
| `settings_update` | `PATCH /api/account/preferences` | names of the settings changed |
| `contact_added` / `contact_removed` | Settings → Contacts | channel |
| `prediction_completed` | `POST /api/disease/analyze` and `/predict` (signed in) | outcome tier, crop |
| `prediction_failed` | invalid/unreadable image, analysis unavailable, model/internal error | reason code |
| `assistant_conversation` | a conversation is created | — |
| `assistant_message` | a question is answered | whether the answer was grounded |
| `history_access` | the history list is opened (at most one per 10 minutes, to avoid noise) | — |
| `history_delete` / `conversation_delete` | removal | scope (`one`/`all`), count |
| `data_export` | "Download my data" | — |
| `session_revoked` | "Sign out all other devices" | count |

**Never recorded** (in the timeline or the audit log): passwords or password hashes, session or CSRF tokens, cookies, e-mail addresses, usernames. This is enforced twice: callers pass only the fields above, and `_clean()` drops any detail whose *key* looks like a credential or contact (`pass|otp|code|token|secret|cookie|session|csrf|contact|email|phone`). Tests: `test_activity_is_isolated_and_never_contains_secrets_or_contacts`, `test_no_code_session_or_contact_appears_in_logs_audit_or_activity`.

A separate **security audit log** (`audit_log`) records operational events (code requested/verified/failed, rate limits, delivery failures, admin actions); see `V7_SECURITY_REPORT.md` §4.

## 2. Personal dashboard

`GET /api/me/dashboard` runs aggregate queries over the signed-in user's own rows only; the page shows exactly what it returns:

* welcome message with the user's first name and date;
* **Analyses** (count), **Last 30 days** (count), **Conversations** (count), **Typical speed** (mean `processing_ms`; "n/a" when there is no data) — each KPI has a one-line definition;
* a 30-day bar chart of analyses per day (every bar is a count of rows; hover/focus shows date and value);
* **Crops you analyse most** (top 6 by count) and **Outcomes** by tier;
* recent predictions (opens the stored result), recent conversations (reopens the conversation), the activity timeline;
* profile completion (8 steps: name, email, language, role, country, state, crops, photo) with the missing steps listed;
* **Quick analysis**: a real file picker that hands the chosen photograph to the Detect page; **Use camera**;
* system status from `/api/health`.

An empty account shows empty states ("No analyses yet…", "Your most frequently analysed crops will appear here.") — there is no sample or placeholder data anywhere. Tests: `test_dashboard_figures_are_this_users_own_records` (two users, different figures, 30 daily points), the Vitest empty-account test, and the browser run (new account shows 0 / "No analyses yet", then 1 after a real analysis).

## 3. Prediction history

Stored per analysis in `user_predictions` (see `V7_DATABASE_ARCHITECTURE.md` §2): crop, disease, tier, fused confidence, each model's raw and calibrated score, processing duration, timestamp, a compact re-openable result (tier explanation, per-model top-3, fusion summary, verification summary and reasons; **no** photograph and **no** 36-value score vectors, ≤ 64 KB).

`GET /api/me/predictions?q=&crop=&tier=&sort=&order=&page=&per_page=` — search (crop, disease, file name; `%`/`_` escaped), filter by crop and outcome, sort by date / confidence / crop / disease / outcome / processing time, pagination (10/25/50). The page shows crop, disease, outcome badge (text, not colour alone), confidence, date, processing time and whether the photograph was kept; **Open** shows the stored detail, **Remove** deletes one entry (with confirmation), **Clear all** deletes everything.

The detail page (`/history/:id`) shows the tier and its plain-language meaning, fused confidence, the confirmation threshold, per-model scores, the verification summary and reasons, and a link to ask the assistant about the result. **If no photograph was retained it says so** ("No photograph stored … only the result is available here") and shows no image; nothing is invented or reconstructed.

**Photographs.** Not stored by default. Stored only if the account preference *Keep my photographs with my results* is on **and** the analysis request ticks *Keep this photograph…*; the file is a re-encoded private copy served only to its owner and deleted with the entry or the account. Tests: `test_photo_is_kept_only_with_the_preference_and_an_explicit_request`, `test_no_photograph_is_stored_without_a_stored_preference_and_request`.

Saved outcomes include every tier (a "Possibly unsupported" or "Uncertain" analysis is a legitimate record of what Plantify said); single-model predictions are stored with tier `SINGLE_MODEL`, never as "Confirmed".

The anonymous per-browser history (`/api/history`) is unchanged for guests and is not shown to, or importable by, a signed-in user (it is keyed by an unauthenticated id, so claiming it would be unsafe).

## 4. Assistant history

The **assistant itself is unchanged**: TF-IDF retrieval over the knowledge base with intent routing (rules and, when its checkpoint loads, the small GRU intent model); the result-page evidence uses Qdrant retrieval filtered by class and section. **There is no language model**, and the screen says so. Conversation storage wraps it:

* `POST /api/me/conversations` (new, optional `context_label` from a diagnosis), `GET /api/me/conversations?q=` (list and search titles + message text), `GET/PATCH/DELETE /api/me/conversations/<id>` (open, rename, delete), `POST /api/me/conversations/<id>/messages` (ask).
* A message pair is stored per question: the user's text, and the assistant's reply text with its `grounded` flag and **exactly the sources the retrieval step returned** (none when ungrounded — nothing is fabricated; `test_assistant_conversation_lifecycle` asserts this and that a stored context label is used).
* UI: conversation list with search, new conversation (created on the first question), rename, delete, reopen after reload (verified in the browser run), suggestions and follow-ups preserved.

## 5. Where to look

`backend/services/user_data.py`, `backend/auth/activity.py`, `backend/routes/me_routes.py`; front end `pages/Dashboard.jsx`, `pages/MyHistory.jsx`, `pages/Assistant.jsx`, `components/Charts.jsx`.
