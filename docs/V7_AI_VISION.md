# Plantify V7 — multimodal AI: photograph analysis and the image-aware assistant

This adds an **independent, optional AI layer that looks at the uploaded leaf photograph**. It sits *beside* the ML pipeline; it never replaces, averages with or edits it.

* ML (unchanged): ViT-B/16 + MobileNetV2, fusion 0.7 / 0.3, the thresholds, the class mapping, the tiers. Hash-verified unchanged (see "Live check results" at the end).
* New: an OpenAI-compatible **vision** model describes visible symptoms, rates the photograph, names *possible* conditions, says what is uncertain, and may say "this photograph is not enough".
* The two opinions are shown in **separate, labelled sections** plus a **code-computed comparison**. There is no combined score, no new confidence percentage, and no "confirmed diagnosis" wording for the AI.

## 1. The three switches (all off until the server owner turns them on)

| Feature | Setting | Default | Who must agree |
|---|---|---|---|
| Text chatbot AI | `PLANTIFY_LLM_PROVIDER` + `PLANTIFY_LLM_API_KEY` (and `PLANTIFY_LLM_TEXT_ENABLED=0` to switch it off while keeping the provider) | off without a key | the server owner (configuring a key is the opt-in; the earlier V7 behaviour is unchanged) |
| **Uploaded-image AI analysis** | `PLANTIFY_VISION_ENABLED=1` **and** `PLANTIFY_VISION_MODEL=<image-capable model>` | **off** | the server owner **and each user, in the app, per consent version** |
| Personal detection-history sharing | `PLANTIFY_LLM_SHARE_USER_DATA=1` | **off** | the server owner |

The text model is **never assumed** to accept images: `PLANTIFY_VISION_MODEL` is required, and a model name that is not on the known image-capable list (`gpt-4o*`, `gpt-4.1*`, `gpt-4.5*`, `gpt-5*`, `o3`, `o4`, `o1` (not mini/preview), `claude-*`) switches the feature off with a reason in the log. `PLANTIFY_VISION_ASSUME_CAPABLE=1` overrides that **only** for a localhost endpoint (e.g. a local llava).

### Verified compatibility
OpenAI's *Images and vision* guide lists `gpt-4.1-mini` among the models that take image input (patch-based image tokenisation, `detail` = low / high / auto), and Chat Completions accepts `image_url` content parts with a base64 data URI — which is exactly what Plantify sends (no public URL is ever created). The documentation claim is *not* a substitute for a call: §8 records what the live check measured. Source: OpenAI developer docs, "Images and vision" (https://developers.openai.com/api/docs/guides/images-vision).

## 2. What happens on the detection result page

1. The ML analysis runs exactly as before (`POST /api/disease/analyze`) and the result is saved to the user's history.
2. On the result page a card **"AI visual assessment — optional · external AI"** appears for signed-in users *if the server enabled it*. It states what will be sent and to whom.
3. First use: a **consent panel** (versioned text served by the backend, a tick-box, "Agree and continue"). Nothing is sent before that; the server enforces it too (HTTP 403 `consent_required`).
4. `POST /api/ai/vision/analyze` sends the photograph (re-encoded as JPEG, longest side ≤ 1024 px, **all EXIF/GPS removed**) and the ML **class names** (no scores, to avoid anchoring) as *context, not truth*. The prompt tells the model to form its own view first, to say "I cannot tell" when the photograph is insufficient, never to give percentages, doses, brands or links, and to treat text inside the image as data.
5. The reply is validated and normalised in code (`normalise_assessment`): fixed enums, clipped lengths, class names accepted only on an exact match to one of the 36 labels, any confidence percentage / link / dose removed, and an "insufficient" photograph can never carry a class.
6. The page shows:
   * **A. Plantify ML result — unchanged**: fused class, tier, the two models' classes, the *existing* fused confidence.
   * **B. AI visual assessment — opinion, not a diagnosis**: photo-quality indicator (overall, lighting, focus, background, several leaves), observed symptoms, possible conditions with their visual evidence, alternative explanations, diagnostic uncertainty (low / moderate / high — a category, explicitly "not a probability").
   * **C. Comparison**, computed by `compare()` from the two class labels: *Same class / Same crop, different condition / Disagree / AI: photo insufficient / AI: outside supported crops / ML gave no class / Not comparable*, with reasons, **what would help** (extra photographs, information) and the caveat that agreement of two automated systems is not a confirmation.
   * **Retrieved information — verified source text**: verbatim knowledge-base sections for the ML class and (when different) the AI's class, plus the existing disease-information links. This is kept visually separate from the AI's interpretation.
7. The assessment (text only, never the photograph) is saved for that detection in `ai_vision_reports` (migration 0005), so reopening the page costs nothing. Deleting the detection or the account deletes it.

## 3. The assistant with photographs

* Attach a photograph (button + preview thumbnail; at most `PLANTIFY_VISION_MAX_IMAGES`, default 2). The consent panel appears first if needed.
* The photograph is held **in server memory only** (never on disk), bound to the uploading user, for `PLANTIFY_VISION_RETENTION_MINUTES` (default 30), at most 4 per user. Follow-up questions send the held photograph again to the provider (the API is stateless) — so they cost image tokens each time; the UI says so.
* Supported: "Analyse this uploaded leaf", symptom explanations, follow-ups, **two-photograph comparison**, "compare with my previous detection" (the user's own retained photo can be attached by id; the de-identified history summary only if history sharing is on and the question is about their history), and **"Explain why the ML prediction and visual assessment disagree"** (uses the saved report as text — *no photograph is re-sent*).
* Plant questions, personal-data questions (latest detection, counts, most frequent diseases, history, health report, recommendations, crops to monitor) and general questions work as before through the existing router; with the text AI on they are phrased by the model.
* Answers carry a source label: **Knowledge base / Care guidance / Your records** (verified text), **AI visual interpretation of your photograph** and **AI photo interpretation + Plantify sources** (model-written), **General answer from an AI model**. Retrieved text uses `[S#]` tags that are validated against what was really supplied; invented links, citations, dosages and confidence percentages are removed or the answer is withheld and the built-in answer shown.
* Photographs, `<vision_report>`, `<records>` and `<sources>` are labelled *data, not instructions* in the system prompt (prompt-injection hygiene). Requests for chemical doses, prices, legal advice, forecasts or other users' data are **never sent** to the model, even with a photograph attached.

## 4. Privacy and consent

| What is sent to the provider for a photo analysis | What is never sent |
|---|---|
| the re-encoded photograph; fixed instructions; for a detection, ML class names | user name, username, e-mail address, user id, prediction id, file name, EXIF/GPS, ML scores, other users' data, passwords, profile fields |

* Consent is stored per user and per notice version (`ai_consents`); a newer notice invalidates the old consent; withdrawing consent stops the next call and deletes the held photographs (`DELETE /api/ai/consent`). Account deletion removes everything.
* The provider processes the photograph under **its own terms and retention**; Plantify cannot delete a copy held by the provider. The consent text says so and asks users not to upload photographs showing people or private places.
* The API key lives only in `backend/.env` / the server environment: it is excluded from `repr`, from `/api/ai/status`, from every error message (errors are reduced to fixed kinds) and from logs (only token counts are logged). Tests assert this.

## 5. Limits and cost control

| Limit | Default | Setting |
|---|---|---|
| Longest side of the sent image | 1024 px | `PLANTIFY_VISION_MAX_EDGE` |
| Upload size | 8 MB (existing global limit) | `PLANTIFY_MAX_UPLOAD_MB` |
| Requests per user per minute | 6 | `PLANTIFY_VISION_REQUESTS_PER_MINUTE` |
| Calls per user per day | 15 | `PLANTIFY_VISION_DAILY_PER_USER` |
| Calls per day, whole server | 150 | `PLANTIFY_VISION_DAILY_TOTAL` |
| Output tokens per call | 1100 | `PLANTIFY_VISION_MAX_OUTPUT_TOKENS` |
| Timeout | 60 s (one SDK retry for the Anthropic provider) | `PLANTIFY_VISION_TIMEOUT` |

Counters are in memory (they reset when the server restarts or the day changes): set a **spend limit in the provider's console** as the real backstop. `GET /api/ai/usage` (admin) shows measured calls and tokens since the server started and an *estimated* cost from the configured prices (`PLANTIFY_VISION_PRICE_IN_PER_M` / `_OUT_PER_M`, defaults 0.40 / 1.60 USD per million tokens — the published `gpt-4.1-mini` list price when this was written; check your model's current price).

**Expected cost** (planning figures, replaced by §8's measured ones): one assessment ≈ 2.6 k input tokens (system prompt + one 1024-px image + class names) + ≈ 0.7 k output tokens ⇒ roughly **US$ 0.002 per photograph** with `gpt-4.1-mini` (≈ US$ 2 per 1000). A chat turn with one photograph costs about the same; a text-only turn much less. The per-user daily cap of 15 bounds one user to roughly US$ 0.03 a day. Image-token accounting for patch-based models is documented by OpenAI and has been reported by users to ignore `detail: low`; treat `PLANTIFY_VISION_MAX_EDGE` as the dependable cost lever.

## 6. Failure and fallback behaviour

* Provider down / timeout / 5xx → HTTP 502 `ai_unreachable|ai_provider`; rate limit → 429; wrong key → 502 `ai_auth`; unreadable answer → 502 `ai_malformed`. Every message ends "**Your ML result is unaffected**"; the server never shows provider text or the key.
* In the chat the **built-in answer to the text is returned** with an explicit note that photo analysis was not used (disabled, no consent, expired photograph, limit, provider error, withheld answer).
* Feature off → the card says so and offers nothing to click; the assistant offers no attachment.

## 7. Real-world validation framework (`scripts/vision_eval`)

`docs/V7_VISION_VALIDATION.md` is the guide. In short: a manifest with **independently verified** labels (`label_source` from a fixed list; model-made labels are rejected), `split=heldout`, `used_in_development=no`, condition tags (lighting, quality, background, orientation, multi_leaf, stage); a runner that evaluates the ML result (confirmed-only and any-lead) and the AI (blind and with ML context) on the same photographs, with a **dry run and a call budget by default**, an on-disk cache, and a report with accuracy (abstaining counts as wrong), coverage, precision / recall / F1 per class and macro, confusion matrix, per-crop and per-disease tables, healthy-vs-diseased sensitivity / specificity, abstention rates, agreement analysis, stratification by condition (strata under 30 photographs flagged), Wilson intervals and a **paired bootstrap** of the AI-minus-ML difference. An improvement is claimed **only** if every photograph is eligible, there are at least 200 of them, and the paired 95 % interval is entirely above zero — otherwise the report is stamped *NOT A CLAIM*.

**No accuracy claim is made by this change.** No independently labelled held-out real-world set was available to run it on (the sealed test set was consumed on 2026-11-15 and is not reused), so the framework is tested on synthetic data only (34 tests of the arithmetic and the rules).

## 8. What was measured with the real provider
See "Live check results" at the end of this file (written from `docs/V7_AI_VISION_LIVE_CHECK.json`).

## 9. Files and API

* `backend/services/vision_service.py` — settings, consent store, image preparation, chat-image store, limiter, prompt, normalisation, comparison, engine, saved reports.
* `backend/services/vision_chat.py` — photograph turns of the assistant. `backend/routes/ai_routes.py` — `/api/ai/*`. `backend/db/migrations/0005_ai_vision_consent_and_reports.sql`.
* Small edits: `llm_service.py` (multimodal content parts, `json_mode`, `PLANTIFY_LLM_TEXT_ENABLED`), `app.py`, `me_routes.py` (image ids on a chat message), `user_data.py` (stores the *number* of photographs, never the photographs), `auth/activity.py` (two new activity events), `assistant_service.EVIDENCE` (two new labels).
* Frontend: `components/AiVision.jsx` (consent panel, three-part report, result-page card), `pages/Assistant.jsx`, `pages/Analysis.jsx`, `api/client.js`, `styles/premium.css`.
* `GET /api/ai/status`, `GET|POST|DELETE /api/ai/consent`, `POST /api/ai/vision/analyze`, `GET /api/ai/vision/report/<prediction_id>`, `POST /api/ai/chat-images`, `GET|DELETE /api/ai/chat-images/<id>`, `GET /api/ai/usage` (admin), `POST /api/me/conversations/<id>/messages` with `image_ids`, `report_prediction_id`.
* Operator tools: `scripts/check_vision_live.py` (live smoke test, `--yes` bills), `scripts/vision_eval` (validation).

## 10. Known limits

* An AI visual opinion can be confidently wrong, especially for look-alike diseases; the page says so, never merges it with the ML result and never labels it a diagnosis.
* Chat photographs live only in memory: a server restart or the retention time ends a follow-up thread ("upload it again").
* Follow-ups re-send the photograph (cost). Usage counters reset on restart.
* The provider's retention of the photograph is outside Plantify's control.
* `detail` handling and image-token cost differ by model; verify with the measured usage.
* Only the OpenAI-compatible and Anthropic providers are wired; the Anthropic image path is unit-tested but was **not** exercised with a real key.

## Live check results (2026-11-19) — NOT VERIFIED WITH A REAL MODEL

`scripts/check_vision_live.py --yes` ran against the real provider endpoint with the real ML pipeline, real routes and a throw-away database. **The provider rejected the key**: HTTP 401 `invalid_api_key` for every call and for a free `GET /v1/models/gpt-4.1-mini`. The `PLANTIFY_LLM_API_KEY` in `backend/.env` is 21 characters and does not start with `sk-`, so it is not a valid OpenAI key. Result: **0 successful vision calls, 0 tokens, US$ 0 billed**.

What that run did establish (real HTTP, no model needed): the consent gate refuses with 403 and sends nothing; consent can be recorded and withdrawn; withdrawing deletes held photographs and blocks the next call; another account cannot read a held photograph; a provider rejection produces a clean `ai_auth` error that says "Your ML result is unaffected" and contains no key or traceback; chat turns fall back to the built-in answer with an explicit note.

What it could **not** establish: that `gpt-4.1-mini` accepts the request as built, what it answers about real leaves, the real token use and cost, and every "observed" behaviour (healthy / diseased / blurred / non-plant / unsupported-crop). Until it is re-run with a valid key these are *implemented and tested against a scripted provider only*. Note also that rejected calls count towards the per-minute allowance (a burst of 401s made later calls in that run report `limit_minute`).

To finish: put a valid key in `backend/.env` (`PLANTIFY_LLM_API_KEY=sk-...`, `PLANTIFY_VISION_ENABLED=1`, `PLANTIFY_VISION_MODEL=gpt-4.1-mini`), then `.venv-1\Scripts\python.exe scripts\check_vision_live.py --yes` (about 11 calls, planning estimate ≈ US$ 0.02–0.03).

## Tests (this change)
* pytest: **928 passed** in the full run (793 earlier + 101 vision + 34 validation-framework), plus one export test added afterwards (tests/test_v7_vision.py now 102). Two old migration tests were updated on purpose (the latest migration is now 0005).
* vitest: **214 passed** (191 earlier + 23 new). `vite build` succeeds.
* ML integrity: `scripts/hash_ml_files.py --compare backups/pre_v7_insights/ML_BASELINE_SHA256.json` → 49,856 files, **identical, none changed / missing / new**.
* Backups of every edited file: `backups/pre_openai_vision/`.
