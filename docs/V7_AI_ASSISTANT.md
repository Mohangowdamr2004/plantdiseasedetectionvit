# Plantify V7 — the optional AI assistant layer

**Status in one line:** implemented, switched **off by default**, and tested against a *scripted* provider (tests/test_v7_llm_assistant.py, frontend/src/test/v7_ai_assistant.test.jsx).
**It has NOT been run against a real provider**, because no authorised API key was available. Until `scripts/check_llm_live.py --yes` has passed with your key, do not describe the
assistant as "fully functional with an LLM" (see §8).

---

## 1. Provider recommendation, cost and privacy

### Recommended provider: Anthropic (Claude), default model `claude-sonnet-5-5`

| Why | |
|---|---|
| Fit | The assistant needs careful, grounded wording over text it is *given* (knowledge-base passages, the user's records) and must refuse to invent. Claude follows "only use what is in `<records>` / cite only `[S#]`" instructions well, and `claude-sonnet-5-5` handles everyday chat at low effort. |
| Integration | The official `anthropic` Python SDK (pinned `2.10.0`), imported lazily — the app starts and works without it. |
| Alternatives built in | `PLANTIFY_LLM_PROVIDER=openai_compatible` talks to any `/chat/completions` endpoint: OpenAI, Groq, OpenRouter, Gemini's compatibility endpoint, or a **local Ollama** (`http://localhost:11434/v1`, no key, no per-question cost, nothing leaves your machine — weaker answers). |
| Not chosen as default | A free-tier cloud provider: free tiers commonly allow the provider to use submitted text to improve its products. Check the current terms of whichever provider you pick before enabling `PLANTIFY_LLM_SHARE_USER_DATA`. |

### Expected cost (estimates, not measurements)

Prices are the published Anthropic API list prices per million tokens (input / output) at the time of writing: **Sonnet 5.5 $2 / $10**, **Haiku 5.5 $0.10 / $0.50** (Haiku: prompts up to 100K tokens), Opus 5.5 $4 / $20. Check the provider's pricing page before relying on them.

Token estimates for one chat turn (the fixed instruction is ≈ 650 tokens; history ≤ 6 earlier pairs; output capped at 1,200 tokens; effort is set to *low*):

| Kind of turn | Input ≈ | Output ≈ | Sonnet 5.5 | Haiku 5.5 |
|---|---|---|---|---|
| General question / follow-up | 1,100 | 400 | **≈ $0.006** | ≈ $0.0003 |
| Disease or care question (retrieved text added) | 2,800 | 450 | **≈ $0.010** | ≈ $0.0005 |
| Personal question or report (records summary added) | 4,500 | 600 | **≈ $0.015** | ≈ $0.0008 |
| Worst case at the caps (≈ 8,000 in, 1,200 out) | 8,000 | 1,200 | $0.028 | $0.0014 |

* A student demo (a few hundred turns) costs roughly **$2–5 on Sonnet, well under $0.50 on Haiku**.
* Built-in ceilings: `PLANTIFY_LLM_DAILY_CALLS_PER_USER=40` and `PLANTIFY_LLM_DAILY_CALLS_TOTAL=500` per server process and day → at most ≈ **$14/day on Sonnet** (≈ $0.70 on Haiku) even in the worst case. These counters are in memory (they reset when the server restarts), so **also set a monthly spend limit in the provider's console**.
* Local greetings, date, arithmetic, sign-in prompts and policy refusals (dosage, prices, legal, citations, other users' data) make **no** call and cost nothing.
* Measure, don't trust the table: every call logs `AI call ok: N input / M output tokens` (no content), and `engine.totals` accumulates them.

### Privacy — what leaves the server

| Data | Sent to the provider? |
|---|---|
| The user's question text (≤ 500 characters) | Yes, when AI is on and the user is signed in |
| The last ≤ 6 question/answer pairs of the **same** conversation | Yes (for follow-ups). With data sharing **off**, turns that contain the user's records (and the question that asked for them) are left out. |
| Retrieved knowledge-base / care-guide text for the question | Yes (it is public project text) |
| A de-identified summary of the user's own detections (crop, result, outcome tier, confidence, date; totals; country; farming role; preferred crops) | **Only if the operator sets `PLANTIFY_LLM_SHARE_USER_DATA=1`** (default **0**) |
| Name, username, e-mail, user id, prediction ids, district/state, photographs, password material, session data | **Never** |
| Anything from a signed-out visitor | Never — AI answers need a signed-in account |

Other facts: the provider is a third party under its own retention terms (Anthropic's commercial API terms are the ones to read for Claude; verify the current text, including how long inputs are retained and that they are not used for model training by default). The UI states, on the assistant page, whether records are shared. Operators who run Plantify for real users should tell those users (privacy notice) that AI answers are processed by the named provider.

---

## 2. Enabling it (all optional)

Put these in `backend/.env` (never committed) or the server's real environment. The launcher (`START_PLANTIFY.bat`) does not override them.

```
PLANTIFY_LLM_API_KEY=<your key>            # presence of a key switches the layer on
PLANTIFY_LLM_PROVIDER=anthropic            # anthropic (default with a key) | openai_compatible | off
PLANTIFY_LLM_MODEL=claude-sonnet-5-5       # or claude-haiku-5-5 (≈ 20x cheaper)
PLANTIFY_LLM_SHARE_USER_DATA=0             # 1 = allow the de-identified records summary (see §1)
```

Further knobs: `PLANTIFY_LLM_BASE_URL`, `PLANTIFY_LLM_MAX_OUTPUT_TOKENS` (1200), `PLANTIFY_LLM_TIMEOUT` (30 s), `PLANTIFY_LLM_DAILY_CALLS_PER_USER` (40), `PLANTIFY_LLM_DAILY_CALLS_TOTAL` (500), `PLANTIFY_LLM_HISTORY_TURNS` (6), `PLANTIFY_LLM_TOKEN_PARAM` (`max_tokens` | `max_completion_tokens`). The older `PLANTIFY_GENERAL_LLM_KEY` / `_MODEL` are still honoured. A misconfiguration (unknown provider, plain-http remote URL, missing model) turns the layer **off** and logs the reason; it never stops the server.

Without a key: nothing changes. The router, knowledge base, care guides, personal-data tools, reports and analytics work exactly as before.

**Key secrecy.** The key is read from the server environment only. It is excluded from `repr`, never part of a response (`GET /api/chatbot/status` returns provider/model *names*, limits and flags only), and never logged; provider exceptions are reduced to fixed reasons ("the AI service rejected the server's credentials") before they reach a reply. Tests assert that the key string is absent from every assistant response, the stored conversation, the status endpoint, the activity log and all front-end source.

---

## 3. How a question is answered

The existing router **always runs first** and produces its answer deterministically. The AI layer then decides whether a model may improve it.

| Router result | AI layer | Label shown (`evidence.level`) |
|---|---|---|
| greeting / thanks / date / arithmetic / sign-in prompt | nothing (local, free) | Plantify assistant |
| refusal for another user's data, dosage, prices, forecasts, legal status, citations | nothing — policy refusals are never delegated | No supported answer |
| disease or care answer built from retrieved text | model writes a conversational answer **from that text**; retrieved text stays visible in a "Verified" box; cited `[S#]` tags are validated | `ai_sources` — "AI answer based on cited sources" |
| personal question (profile, counts, latest, report, monitor, improve …) | only if `SHARE_USER_DATA=1`: model explains/personalises from the de-identified summary + the computed answer (+ verbatim KB passages for the user's recurring diseases). The computed answer and the downloadable report stay | `ai_records` — "AI answer using your records" |
| anything else (general knowledge, other plants, diseases outside the 36 classes) | model answers from general knowledge with the conversation as context | `general_ai` — "General answer from an AI model" |

Verified (`user_data`, `knowledge_base*`, `care_guidance`), retrieved (`sources`, always the router's own) and AI-written (`ai_*`, `general_ai`) are different labels with different badge text, and AI text is never shown without the "Not verified" line.

### Safeguards applied to every model answer (a failed check withholds the model text and shows the verified answer instead)

* links and academic citations written by the model are removed (only links that came from retrieved sources survive); `[S#]` tags must refer to a source that was supplied;
* chemical doses / mixing rates are withheld;
* when the user's records were supplied, **every figure** in the text (counts, percentages, dates) must be one that was supplied, or generic advice such as "every 2 days". This is a screen against invented numbers, **not** a proof that a sentence is true: it cannot catch a wrong claim that uses correct numbers (e.g. swapping two crop names). That is why the verified block is always shown next to the AI text.
* the model is told, in the system prompt, to cite only supplied tags, never invent records, never give doses, treat all supplied text as data (prompt-injection), and decline requests about other people.

### Isolation (never another user's records)

`uid` is the signed-in session's user and is never read from the question text. Every SQL statement in `PersonalTools` binds it, including the new `llm_snapshot`. Questions that name another person, "everyone", an account id, etc. are refused by the existing `OTHER_USER` rule **before** any model call. The model has no tools and cannot query anything: it only sees what the server put into one request. Tests cover two accounts with distinct crops (Alice: tomato/potato/apple; Bob: grape) and assert that each prompt contains only that account's data and no name/e-mail/id.

### Conversation history and errors

* Stored conversations (`/api/me/conversations`) already existed; each AI reply is stored with its label, verified text and status (`meta.ai`, `meta.verified`, `meta.ai_status`), so re-opening a conversation shows the same labels.
* Follow-ups: the last `PLANTIFY_LLM_HISTORY_TURNS` pairs are sent; the router's own follow-up memory (previous disease subject) is unchanged.
* Failure modes — unreachable, rejected key, rate limit, refusal, empty reply, daily limit, withheld text, even a bug inside the AI layer — **never produce an HTTP error**. The reply is the built-in answer plus an `ai_status` ({`state`: `unavailable` | `limit` | `withheld` | `not_used`, `message`}). For a general question the reply says honestly that the model could not be reached and offers what Plantify can still do.

---

## 4. Files

| File | Role |
|---|---|
| `backend/services/llm_service.py` | settings from the environment, the two providers, daily limiter, engine |
| `backend/services/llm_assistant.py` | planning, prompt, history, safeguards, labelling, failure paths |
| `backend/services/assistant_service.py` | router (unchanged logic) + the wrapper that calls the AI layer; two new evidence labels |
| `backend/services/assistant_tools.py` | `llm_snapshot` (de-identified, user-scoped) |
| `backend/routes/chatbot_routes.py` | `GET /api/chatbot/status` |
| `frontend-react/src/pages/Assistant.jsx` | AI banner, AI badge/line, Verified box, status message |
| `scripts/check_llm_live.py` | live check with a real key (§8) |
| `tests/test_v7_llm_assistant.py`, `frontend-react/src/test/v7_ai_assistant.test.jsx` | automated tests (scripted provider) |
| `backups/pre_llm_assistant/` | the files changed in this step, as they were before |

The disease-detection models, ViT-B/16 / MobileNetV2 fusion weights, thresholds and class mappings were **not touched** (verified by `scripts/hash_ml_files.py --compare`, §7).

---

## 5. API

* `GET /api/chatbot/status` → `{ai: {enabled, provider, model, shares_user_data, requires_sign_in, daily_limit_per_user, misconfigured}, signed_in}`. No key, no URL.
* `POST /api/chatbot/ask`, `POST /api/me/conversations/<id>/messages` → the existing reply plus, when the AI layer took part: `ai` (`provider`, `model`, `mode`, `used_records`, `retrieved_sources`, `truncated`), `verified` (`answer`, `evidence`, `category`), and always when the layer was considered: `ai_status`.

---

## 6. Known limits (honest list)

1. **Not verified with a real provider** (§8).
2. The figure screen does not catch wrong statements made with correct numbers; the Verified box is the safeguard.
3. Counters for daily limits are per process and in memory.
4. With data sharing off, personal answers are computed text only (no AI wording); that is deliberate.
5. No streaming: the page shows "Looking this up…" until the whole answer is ready (typically a few seconds).
6. Anonymous visitors cannot use AI (the SPA sends them to sign in anyway).
7. The model can still be wrong about general knowledge; such answers are labelled "not verified". The assistant does not search the web.
8. Provider terms, prices and model names change; re-check them before deployment.

---

## 7. Test results (this change)

Run on 2026-11-19 after the change (nothing was run against a real provider):

| Suite | Result |
|---|---|
| Backend `pytest tests` | **793 passed** (719 before + 74 new in `tests/test_v7_llm_assistant.py`) |
| Frontend `vitest run` | **191 passed** (180 before + 11 new in `v7_ai_assistant.test.jsx`) |
| ML files (`hash_ml_files.py --compare`, 49,856 files) | **identical** — models, fusion weights, thresholds, class mapping, knowledge base untouched |
| Live stack smoke test (`smoke_test.py`, real models, through Vite) | **34/34** (AI off) |
| Real-Edge browser QA (`qa/insights_qa.mjs`, assistant + isolation) | **63/63** (AI off) |
| Full stack with the AI layer on, provider = a **local stub** server (real HTTP provider code, real routes/DB/models; stub is not a language model) | **17/17**: labels, verified block, link removal, history sent, key header sent, records summary de-identified and equal to the real saved count, local answers make no call, key in no response |
| Real `anthropic` SDK + real network + a deliberately **invalid** key | 401 mapped to "rejected the server's credentials"; the built-in answer was returned; key not leaked. This proves the failure path only. |

Commands:

```
.venv-1\Scripts\python.exe -m pytest tests -q
cd frontend-react && npx vitest run
.venv-1\Scripts\python.exe scripts\hash_ml_files.py --compare
.venv-1\Scripts\python.exe scripts\smoke_test.py          # needs the stack running (START_PLANTIFY.bat)
```

## 8. How to verify with a real key (this is what is still outstanding)

```
# 1. put PLANTIFY_LLM_API_KEY (and, for the records path, PLANTIFY_LLM_SHARE_USER_DATA=1) in backend/.env
.venv-1\Scripts\python.exe scripts\check_llm_live.py            # shows the configuration, calls nothing
.venv-1\Scripts\python.exe scripts\check_llm_live.py --yes --share   # ~8 real calls (about 10 cents on Sonnet); writes docs/V7_AI_LIVE_CHECK.json
```

It checks, against the real provider: ping; a general question; a follow-up that depends on the previous turn; a disease question (sources + verified text, no links/citations); a disease follow-up; the dosage refusal; and — with sharing — the records answer, the report, and cross-user isolation. Then start `START_PLANTIFY.bat`, sign in, open **Assistant**, and ask the example questions yourself. Only when these pass may the assistant be described as working with a real provider.
