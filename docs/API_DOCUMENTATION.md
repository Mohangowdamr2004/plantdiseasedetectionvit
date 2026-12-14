# REST API

Base URL (default): `http://127.0.0.1:5000` · Content types: JSON, `multipart/form-data` for uploads · CORS: `http://localhost:5173`.

Every response uses one envelope:

```json
{ "success": true,  "data": { ... } }
{ "success": false, "error": { "code": "invalid_image", "message": "human readable", "details": null } }
```

History is partitioned by an optional header `X-Client-Id` (8–64 chars `[A-Za-z0-9_-]`; the React app creates one per browser).
It is **not** authentication.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | liveness, device, which models have checkpoints |
| GET | `/api/models` | list models, availability, default |
| POST | `/api/disease/predict` | classify a leaf image |
| POST | `/api/chatbot/ask` | source-grounded agricultural Q&A |
| GET | `/api/chatbot/suggestions` | covered crops + example questions |
| GET | `/api/chatbot/info` | which text-pipeline parts are active; RNN training-data provenance |
| GET | `/api/chatbot/status` | whether the OPTIONAL AI layer is on (provider / model names, limits, data-sharing flag; never a key) - see `docs/V7_AI_ASSISTANT.md` |
| GET | `/api/history` | this client's prediction history (`limit`, `offset`) |
| DELETE | `/api/history` | delete this client's history |
| GET | `/api/model/performance` | the measured comparison report (or an honest "not available") |
| GET | `/api/model/confusion-matrix/<eval_name>` | PNG confusion matrix of an evaluated model |
| GET | `/api/reference/healthy` | which crops have a verified healthy reference example (and which do not) |
| GET | `/api/reference/healthy/<crop_key>` | the healthy reference photograph (JPEG) for a crop, e.g. `tomato`, `corn_maize`, `pepper_bell` |
| POST | `/api/disease/analyze` | image-aware, evidence-checked analysis: three trained models + visual / text retrieval + verification |
| GET | `/api/rag/reference/<ref_id>` | thumbnail (JPEG) of a retrieved reference photograph |
| GET | `/api/model/external-evaluation[?detail=1]` | measured accuracy on independent real-world photographs (kept separate from the lab test accuracy) |
| POST | `/api/feedback` | report a wrong prediction (stored as *pending*; never ground truth) |
| GET | `/api/feedback` | this client's own reports and their review status |

### GET /api/health
```json
{"success": true, "data": {"status": "ok", "service": "plantify-backend", "device": "cpu", "uptime_seconds": 11.3,
 "models_available": ["vit_legacy"], "models_unavailable": ["vit", "mobilenetv2", "cnn"],
 "knowledge_base_documents": 36, "max_upload_mb": 8}}
```
`models_available` lists only models whose checkpoint exists — an untrained model is never reported as ready.

### GET /api/models
`models[]`: `key` (`vit` | `mobilenetv2` | `cnn` | `vit_legacy`), `label`, `kind`, `role` (`primary` | `comparison` | `reference`),
`available`, `unavailable_reason?`, `supports_explanation`, `explanation_method` (`attention_rollout` for the ViT models, `grad_cam` for MobileNetV2 and the CNN), `default`, `description`, `checkpoint`.
`vit_legacy` is the legacy third-party checkpoint, role `reference`.

### POST /api/disease/predict
Form fields: `image` (required file: jpg/jpeg/png/webp, ≤ 8 MB, ≥ 64 px), `model` (default `vit`; aliases `mobilenet`),
`explain` (`true` → explanation heat-map: attention rollout for ViT, Grad-CAM for MobileNetV2/CNN), `save_history` (default true; saved only if `X-Client-Id` is valid).

```bash
curl -X POST http://127.0.0.1:5000/api/disease/predict \
     -H "X-Client-Id: my-browser-0001" \
     -F "image=@leaf.jpg" -F "model=vit" -F "explain=true"
```
Response `data`:
```json
{
  "model": {"key": "vit", "label": "ViT-B/16", "role": "primary", "kind": "vit"},
  "prediction": {"class_index": 28, "raw_label": "Tomato___Late_blight", "plant": "Tomato", "disease": "Late blight",
                 "is_healthy": false, "confidence": 0.9982},
  "top_k": [ {"raw_label": "...", "plant": "...", "disease": "...", "confidence": 0.9982}, "... 3 entries" ],
  "low_confidence": false, "confidence_threshold": 0.6, "inference_ms": 347.9, "device": "cpu",
  "recommendation": {"description": "...", "cause": "...", "treatment": "...", "prevention": "...", "symptoms": "...",
                     "immediate_action": "...", "environmental_conditions": "...", "can_it_spread": "...",
                     "when_to_consult_expert": "...", "available": true, "sources": ["..."], "disclaimer": "..."},
  "confidence_label": "Prediction confidence: 99.8%",
  "confidence_note": "Prediction confidence represents the model's score for its predicted class. It does not indicate the percentage of the leaf or plant affected by disease.",
  "confidence_calibrated": false,
  "structured_guidance": { "...": "see below" },
  "comparison": { "...": "see below" },
  "explanation": { "...": "see below (null unless explain=true)" },
  "history_saved": true, "disclaimer": "..."
}
```

**`comparison`** — healthy-vs-diseased view:
```json
{"status": "diseased", "plant": "Tomato", "disease": "Late blight", "prediction_confidence": 0.9982,
 "reference": {"available": true, "crop": "Tomato", "crop_key": "tomato", "image_url": "/api/reference/healthy/tomato",
               "caption": "Healthy Tomato reference example (not your photo)",
               "provenance": {"source_dataset_path": "MP_dataset/...", "dataset_label": "Tomato___healthy", "dataset_split": "test",
                              "agreeing_models": ["cnn", "legacy_vit_reference", "mobilenetv2", "vit"], "sha256": "...", "selection_rule": "..."}},
 "healthy_appearance": {"available": true, "text": "...", "source": {"document": "legacy_flask_app/knowledge_base/tomato/healthy.md", "section": "Symptoms"}},
 "disease_symptoms": {"available": true, "text": "...", "source": {"document": ".../tomato/late_blight.md", "section": "Symptoms"}},
 "distinguishing_features": {"available": true, "text": "...", "source": {"...": "..."}},
 "note": "The reference is an example photograph ... not an automated measurement of your image ..."}
```
A healthy prediction has `"status": "healthy"`, `"disease": null` and `warning_signs` instead of `disease_symptoms`. For a crop with no healthy class in the dataset (Orange, Squash)
`reference` is `{"available": false, "reason": "No healthy reference image is available for Orange: the dataset has no healthy class for this crop."}` — no image is substituted.
Every text block is verbatim knowledge-base text with its source, or `{"available": false}`.

**`structured_guidance`** — nine-part, source-labelled recommendation:
`fields[]` = disease name, affected crop, symptoms, possible causes, treatment options, prevention methods, agricultural management guidance, recovery monitoring; `extra_fields[]` = what to do now, favourable conditions,
can it spread, when to consult an expert. Each field: `key`, `title`, `status` (`available` | `unavailable`), `origin` (`knowledge_base` | `disease_description_json` | `null`), `text`, `note`, `source {document, section}`.
Top level: `treatment_status` (`source_available` | `unavailable`), `general_guidance[]` (fixed generic statements, **not** from the disease document), `sources[]`, `provenance_note` (knowledge-base texts are project-authored, no external citations),
`safety_note` (present when the text names chemicals), `disclaimer`. When nothing reliable is stored the field's `text` says "Reliable treatment information for this condition is not available in the Plantify knowledge base.
Please consult a local agricultural extension service." `recovery_monitoring` is the knowledge base's *Warning Signs* text with a note that no recovery timeline exists. No dosages or mixing rates are ever produced.

**`explanation`** (only when `explain=true`):
```json
{"available": true, "method": "attention_rollout", "method_label": "Attention rollout (ViT)", "reliable": true,
 "image_size": {"width": 256, "height": 256}, "grid_size": 14, "attention_grid": [[0.0, "..."]],
 "original_jpeg_base64": "...", "heatmap_png_base64": "...", "overlay_png_base64": "...", "overlay_alpha": 0.55,
 "note": "Highlighted regions are where this model placed the most weight ... not confirmed infected pixels ... no infected-area percentage ...",
 "method_note": "Method: attention rollout, available only for the ViT models."}
```
`method` is `attention_rollout` (ViT, legacy ViT) or `grad_cam` (MobileNetV2, CNN). The three images have **identical pixel size** (longest side ≤ 384, aspect ratio preserved);
`heatmap_png_base64` is an RGBA layer whose alpha is the influence value (low influence = transparent), `overlay_png_base64` is the original blended with it at `overlay_alpha`.
`attention_grid` is the raw 0–1 map (14×14 for ViT, 7×7 MobileNetV2, 8×8 CNN). `reliable=false` means the map is near-uniform / empty and no localisation should be read from it.
If the explanation cannot be computed: `{"available": false, "reason": "..."}` (never a placeholder image). There is no infected-area field and none is computed.
(The numbers above are the output of one real request with the legacy ViT checkpoint on a test image, shown for the response
shape only; they are not a model result.) `recommendation` fields are `null` when the source has no text — never invented.
A heat-map is **not** a lesion segmentation (see `docs/KNOWN_ISSUES.md`).

Errors: `400 missing_image | empty_file | invalid_image | unsupported_extension | unsupported_format | image_too_small | image_too_large | unknown_model`,
`413 file_too_large`, `503 model_unavailable` (no checkpoint yet) / `model_error` (could not load, e.g. class-order mismatch).

### Image validation states (field `validation` of every prediction response)

`POST /api/disease/predict` validates the image before it may be presented as a diagnosis. `data.validation.state` is one of:

| State | Meaning | HTTP | `prediction` |
|---|---|---|---|
| `SUPPORTED_PREDICTION` | validated; a disease class was predicted | 200 | present |
| `HEALTHY_PREDICTION` | validated; a healthy class was predicted | 200 | present |
| `LOW_QUALITY_IMAGE` | too small or too blurred for a reliable analysis | 200 | **null** |
| `NON_PLANT_IMAGE` | zero-shot plant-presence check says no plant | 200 | **null** |
| `UNSUPPORTED_CROP` | leaf-like, but not close to the supported crops / photo style (unsupported crop *or* an unfamiliar photo style) | 200 | **null** |
| `OUT_OF_DISTRIBUTION` | does not resemble the supported leaf photographs (not leaf-like, or something unfamiliar) | 200 | **null** |
| `UNCERTAIN_PREDICTION` | resembles supported leaves, but the calibrated score of the best candidate is below the threshold | 200 | **null** (+ unconfirmed `candidates`) |
| `VALIDATION_ERROR` | file unreadable / invalid | **400** `error.details.state` | – |

`validation`: `performed`, `state`, `accepted`, `reason`, `level`, `message`, `checks` (`readable`, `quality {failures, min_side, sharpness, thresholds}`, `plant_presence {plant_prob, leaf_prob, thresholds}`, `domain {method, score, threshold, operating_point}`,
`uncertainty {calibrated_confidence, temperature, threshold}`) and `limitations`. If `performed` is `false` (validation disabled, or the checkpoint is not the one the detectors were fitted on) the prediction is returned **marked unverified**: `state: null`, a message saying it was not validated, and the disclaimer says so.

**A rejected or uncertain response never carries a diagnosis:** `prediction`, `top_k` (empty), `recommendation`, `structured_guidance`, `comparison` and `explanation` are `null` / empty even when `explain=true`, nothing is written to history, and the body adds `guidance`:
`title`, `why`, `request` ("submit a clear photograph of a single leaf from a supported crop"), `capture_guidance` (`origin: system_guidance`, source `backend/guidance/image_capture.md`), `supported_crops[]` (crop, conditions, knowledge-base documents),
`limitations[]`, and for `UNCERTAIN_PREDICTION` `candidate_comparison[]` (knowledge-base *Symptoms* / *Distinguishing Features* text with sources). `candidates[]` (only for `UNCERTAIN_PREDICTION`) hold `calibrated_score` and `confirmed: false`.

**Three different things (also stated in `validation.limitations`):** *classification confidence* = the model's score for its predicted class; *OOD detection* = whether the image resembles the training photographs at all (a separate signal; high confidence never overrides it);
*disease severity* = how much of the plant is affected — **not measured** by Plantify. The checks reduce, but do not eliminate, confident predictions on unrelated images, and they reject many genuine field photographs of supported crops (measured rates: `docs/VALIDATION_RESULTS.md`).

`GET /api/health` → `image_validation {enabled, configured_models, plant_presence_model, quality_thresholds}`. Environment: `PLANTIFY_VALIDATION` (`on` | `off`, default on), `PLANTIFY_VALIDATION_DIR`.
The assistant (`POST /api/chatbot/ask`) answers photo-requirement / rejection questions from `backend/guidance/image_capture.md` (`source_type: "system_guidance"`, cited).

### POST /api/chatbot/ask
Body: `{"question": "...", "context_label": "Tomato___Late_blight"}` (`context_label` optional, from a prediction; ≤ 500 chars).
```json
{"data": {"question": "...", "grounded": true, "answer_type": "knowledge_base", "source_type": "knowledge_base",
  "answer": "**Tomato — Late Blight — Prevention**\n- Use certified disease-free transplants\n...",
  "sources": [{"document": "legacy_flask_app/knowledge_base/tomato/late_blight.md", "title": "Tomato — Late Blight",
               "section": "Prevention", "score": 1.0, "matched_by": "intent"}],
  "scope": {"reason": "named disease", "documents": ["tomato/late_blight.md"], "intent_section": "Prevention"},
  "notes": ["Safety note: ..."]}}
```
Behaviour (all covered by `tests/test_chatbot.py`):
* **Answers are verbatim knowledge-base text** with file + section cited; nothing is generated.
* Scope priority: disease/crop named in the question → current diagnosis (`context_label`) → whole knowledge base (only for
  strong symptom-description matches, labelled "not a diagnosis").
* **Dosage questions** ("how much mancozeb per litre") get the grounded management text if any plus a note: *no dosages are
  provided; follow the label and local extension*. No numeric application rates exist in the knowledge base (tested).
* Off-topic / unsupported questions → `grounded:false`, `answer_type:"fallback"`, `suggestions`.
* A crop-scoped question whose specific words are not in that crop's documents (e.g. "What causes apple scab?") and a disease named for a crop it is not documented for ("apple black rot") → `fallback`; the assistant never substitutes another disease or crop.
* Coverage questions ("What diseases can you detect?") → `knowledge_base` answer listing the 36 classes, with the 36 documents as sources.
* Pure dosage questions → `fallback` that states dosages cannot be provided (plus the safety note).
* Every response carries `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`.
* Every reply has `understanding`: `{method: keyword|gru|none, intent, confidence, gru: {intent, confidence}}` (how the question type was decided).
* Validation errors: `400 invalid_json | missing_question | question_too_long | invalid_context`.

### GET/DELETE /api/history
`GET` → `{"items": [{"id", "created_at" (epoch s), "model_key", "raw_label", "plant", "disease", "is_healthy", "confidence",
"low_confidence", "filename", "top_k"}], "total", "limit", "offset"}` newest first. `DELETE` → `{"deleted": n}`.
Both need `X-Client-Id` (`400 missing_client_id` otherwise). Images are never stored; max 200 rows per client are kept.

### GET /api/model/performance
Serves `ml/reports/model_comparison.json` exactly as written by `ml/evaluation/compare_models.py`:
`{"available": true, "test_split", "models": [{"key","label","accuracy","macro_precision","macro_recall","macro_f1","weighted_f1",
"parameters","model_size_mb","latency_cpu_ms","latency_gpu_ms","training_seconds","epochs_completed","provenance",...}],
"references": [...], "unavailable": [{"key","reason"}], "charts": [...]}`.
If no evaluation exists: `{"available": false, "models": [], "message": "No evaluation report exists yet..."}` — never placeholder numbers.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PLANTIFY_ENV` | `development` | `production` requires `PLANTIFY_SECRET_KEY` |
| `PLANTIFY_SECRET_KEY` | random per process (dev) | reserved for signed cookies; never hard-coded |
| `PLANTIFY_HOST` / `PLANTIFY_PORT` | `127.0.0.1` / `5000` | bind address |
| `PLANTIFY_DEVICE` | `auto` | `cpu` / `cuda` / `auto` (auto picks CUDA if present) |
| `PLANTIFY_MAX_UPLOAD_MB` | `8` | upload limit |
| `PLANTIFY_LOW_CONFIDENCE` | `0.60` | below this the response sets `low_confidence` |
| `PLANTIFY_MODEL_REGISTRY` | `backend/model_registry.json` | model key → checkpoint map |
| `PLANTIFY_HISTORY_DB` | `backend/instance/history.db` | SQLite file |
| `PLANTIFY_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | allowed origins |
| `PLANTIFY_DEBUG` | `0` | Flask debug (never enable on a shared host) |

### POST /api/disease/analyze  (image-aware analysis)

Multipart: `image` (required), `explain=true` (optional, ViT attention heat-map), `save_history` (default true; saved **only** for CONFIRMED results). Header `X-Client-Id` as elsewhere.
Needs the local reference index (`backend/rag_store/`) and the three checkpoints; otherwise HTTP 503 `analysis_unavailable`. No external API key. Invalid / unreadable files: HTTP 400 with the VALIDATION_ERROR guidance.

```jsonc
{ "analysis_id": "…", "status": "CONFIRMED | UNCERTAIN | REJECTED",
  "state": "SUPPORTED_PREDICTION | HEALTHY_PREDICTION | UNCERTAIN_PREDICTION | LOW_QUALITY_IMAGE | NON_PLANT_IMAGE | UNSUPPORTED_CROP | OUT_OF_DISTRIBUTION",
  "primary_model": "vit",
  "image_analysis": { "min_side_px", "sharpness", "brightness", "quality_failures", "plant_score", "leaf_score", "domain_similarity", "lab_photograph_similarity", "thresholds", "how" },
  "candidate": { "raw_label", "crop", "disease", "is_healthy", "prediction_confidence", "calibrated_confidence", "confirmed" } | null,   // null when REJECTED
  "models": [ { "key", "label", "version", "checkpoint", "checkpoint_sha256", "held_out_test_accuracy": { "value", "n_images", "split", "meaning" },
                "predicted_label", "predicted_crop", "predicted_disease", "confidence", "calibrated_confidence", "agrees_with_primary", "top3",
                "per_class_scores": { "<36 classes>": 0.0 }, "score_meaning" } ],             // vit, mobilenetv2, cnn ([] when REJECTED)
  "visual_references": [ { "ref_id", "thumbnail_url", "raw_label", "similarity", "source": "lab|field", "dataset", "license", "matches_candidate" } ],
  "verification": { "status", "rag_verification_status": "verified | partially_verified | evidence_disagrees | insufficient_evidence | not_applicable",
                    "reasons", "reason_text", "summary", "checks": { "model_agreement", "visual_references", "knowledge_base", "calibrated_confidence", "tier" } },
  "evidence": { "passages": [ { "aspect", "section", "document", "text", "similarity" } ], "sources", "note" },   // verbatim knowledge-base text; unconfirmed results get identification-oriented aspects only
  "recommendations": { … structured guidance as in /predict … },                                   // CONFIRMED only
  "uncertain": { "why", "models_that_disagree", "candidate_comparison", "additional_photographs_needed", "safe_plant_care", "measured_reliability_of_agreement", "no_diagnosis_confirmed": true },  // UNCERTAIN only
  "guidance": { … },                                                                                // REJECTED only
  "explanation": { … },                                                                             // when explain=true
  "accuracy_context": { "model_evaluation_accuracy", "external_field_evaluation", "this_image", "distinguish" },
  "latency_ms": 0, "history_saved": false }
```

`prediction_confidence` is a model score, **not** accuracy. `held_out_test_accuracy` describes the model on the PlantVillage test split, **not** this image. `rag_verification_status` is a status, not a probability.
Retrieval only verifies the candidate; it never replaces it.

### POST /api/feedback
Form fields: `analysis_id` (from a CONFIRMED or UNCERTAIN analysis made by this server run), `claimed_label` (one of the 36 classes, must differ from the model's prediction), `note` (≤ 500 chars), `consent_store_image` (`true` + `image` file to let a reviewer see the photograph; it is re-encoded without metadata and stored under its SHA-256).
Returns 201 `{id, status: "pending", message, image_stored}`; errors: `unknown_analysis` (also for REJECTED analyses and expired ids), `invalid_label`, `not_a_correction`, `too_many_pending` (50 per client), `missing_client_id`.
There is **no** review/admin endpoint: verification is done only by a reviewer on the command line (`python -m ml.feedback.review`).

### GET /api/model/external-evaluation
Returns `ml/reports/field/external_eval.json` (pooled and per dataset: accuracy with 95 % CI, macro precision/recall/F1, confirmed coverage and accuracy of the confirmed subset, false rejection / acceptance, status
distribution, visual-retrieval quality, `target_95_percent_reached`). `?detail=1` adds per-class tables and confusion matrices. `{"available": false}` if the report does not exist.

## `GET /api/models` — main workflow (final run)
Returns `{"default": "vit_rw_v3", "models": [...]}` with only the two main-workflow models (`workflow_role`: `primary` / `secondary`). `?all=1` additionally returns the preserved
checkpoints (`main_workflow: false`; the Custom CNN entries have `archived: true`). Every entry now carries `main_workflow`, `archived` and `workflow_role`.

## V6 additions
`POST /api/image/quality` (multipart `image`) -> `{metrics, blocking[], warnings[], tips[], ok_to_predict, summary, limits}`. `/api/disease/predict` and `/analyze` add `quality_advice`; `/analyze` adds `fusion`,
`explanations` (per model key) and per-model `own_confidence_rule`. `/api/chatbot/ask` adds `follow_ups`, `conflicts`, and per-source `rank`, `evidence_id`, `external_sources`.

## V7 additions
* `/api/disease/analyze` now also returns **`tier`**: `{key: CONFIRMED | PROBABLE | UNCERTAIN | UNSUPPORTED | UNSUITABLE, label, kind, headline, meaning, order[5], fused_confidence, confirmation_threshold, probable_threshold, measured_development, note}`.
  A tier only *explains* the existing `status` / `state` (it never changes them, never lowers a threshold): `CONFIRMED` = status CONFIRMED; `UNSUITABLE` = status REJECTED; `UNSUPPORTED` = a prediction at or above the confirmation confidence that a veto-only safety gate stopped;
  `PROBABLE` = status UNCERTAIN, both models name the decided class, fused confidence in [`probable_threshold`, confirmation threshold) and both gates pass; everything else `UNCERTAIN`. An unconfirmed result never has `recommendations`.
  The rule and its development evidence are in the `tiers` block of `backend/analysis_config_v3.json` (fitted by `ml/realworld/v7/tiers.py`, report `ml/reports/v7/tiers.json`).
* `POST /api/image/quality`: each *blocking* item now carries `evidence` (the measured behaviour of that check, from `backend/validation_artifacts/quality_blocking_v7.json`), including the statement that the checks are conservative.
* `/api/chatbot/ask` additionally understands misspellings (`blite`, `symtoms`), "what makes it worse", "how do I tell X from Y" (cites the Distinguishing Features of both diseases), the expert-consultation phrase "call / see / get an expert", and refuses diseases that are not among the 36 classes (`understanding.out_of_scope_disease`) and geography / statistics / labour-cost / prediction questions.

## V7 premium: accounts, personal data, administration (additive; every endpoint above is unchanged)
Envelope as before (`{"success": true, "data": …}` / `{"success": false, "error": {"code", "message", "details"?}}`). Signed-in requests carry the `plantify_session` HttpOnly cookie; every unsafe request (POST/PUT/PATCH/DELETE) that carries a session must send `X-CSRF-Token` (value from `GET /api/auth/me`). Details: `docs/V7_AUTHENTICATION_REPORT.md`, `docs/V7_FINAL_INTEGRATION_REPORT.md` (full table).

* **Authentication (public):** `POST /api/auth/register` `{full_name, username, email, password, confirm_password, remember?}` → `201` + session; `POST /api/auth/login` `{identifier, password, remember?}` (identifier = username or email) → session, or the generic `401 invalid_credentials`, or `429 rate_limited` (+ `Retry-After`); `GET /api/auth/me`; `POST /api/auth/logout`, `/logout-all`, `/session/refresh`; `GET /api/auth/sessions`. Errors name the field in `error.details.field` (`username_taken` / `email_taken` → `409`; `invalid_username`, `invalid_email`, `invalid_name`, `weak_password`, `password_mismatch` → `400`). See `docs/V7_CREDENTIAL_AUTHENTICATION.md`.
* **Account (session + CSRF token):** `GET/PATCH /api/account/profile` (name, language, role, crops, location — never credentials), `PATCH /api/account/identity` (username / email; **needs `current_password`**), `POST /api/account/password` (`current_password`, `new_password`, `confirm_password`; signs the other devices out), `GET/PATCH /api/account/preferences`, `PUT/DELETE/GET /api/account/photo`, `POST /api/account/delete` (`password` + `confirm: "DELETE"`), `GET /api/account/export`, `GET /api/account/options`. Wrong-password answers: `403 wrong_password` (throttled: 5 / 15 min / account).
* **Personal data (session):** `GET /api/me/dashboard`, `GET /api/me/predictions` (`q, crop, tier, sort, order, page, per_page`), `GET|DELETE /api/me/predictions/<id>`, `GET /api/me/predictions/<id>/image`, `DELETE /api/me/predictions`, `GET|POST /api/me/conversations`, `GET|PATCH|DELETE /api/me/conversations/<id>`, `POST /api/me/conversations/<id>/messages`, `GET /api/me/activity`.
* **Admin (role `admin`):** `GET /api/admin/overview`, `GET /api/admin/users`, `POST /api/admin/users/<id>/status`, `GET /api/admin/audit`.
* **Changed behaviour for a signed-in caller:** `POST /api/disease/analyze` and `/predict` save the result to the caller's own history (`saved_prediction_id`, `image_retained` in the response); a photograph is kept only with the account preference *and* `retain_image=true`. `POST /api/feedback` and `GET /api/feedback` are partitioned by account. With `PLANTIFY_REQUIRE_AUTH=1` (default in production) analysis needs a session (`401 not_authenticated`). CORS now allows credentials for the configured origins, `PUT`/`PATCH` and the `X-CSRF-Token` header.
* **Read-only addition:** `GET /api/model/confusion-matrix-data/<eval_name>` → `{classes, matrix, n_test_images, correct, mistakes[], evidence_kind: "laboratory_test_split"}` (the stored matrix, unaltered).

## V7 insights (2026-11-19): disease links, per-detection reports, analytics, assistant router

* **GET /api/disease-info[?label=<class>]** -> the external information page for one of the 36 classes (additive, read-only, public); also attached as `disease_info` to every analysis / prediction result. See [V7_INSIGHTS.md](V7_INSIGHTS.md).
* **GET /api/me/predictions/<id>/report** -> the individual report of one saved detection (probabilities, model outputs, next steps, disease link). Owner only (404 otherwise).
* **GET /api/me/analytics?from=YYYY-MM-DD&to=YYYY-MM-DD&tz=<minutes>** -> aggregates over the caller's own saved detections (timeline, outcomes, crops, diseases, confidence histogram, detection list). 400 `invalid_range` / `invalid_tz` for bad parameters.
* **Analysis results** gain `probabilities` (top-5 of the distribution the decision came from + the remaining mass; read-only) and `disease_info`. **Assistant replies** (`/api/chatbot/ask`, `/api/me/conversations/<id>/messages`) gain `category`, `evidence`, `actions`, `document`, `data_source`, `subject`; `/api/chatbot/suggestions` gains `groups`. Personal questions are answered only for a signed-in session, from that user's own rows.

## Optional AI layer (2026-11-19)

When the operator configures a provider (`PLANTIFY_LLM_*`, off by default) a signed-in user's assistant reply may additionally carry `ai` (`provider`, `model`, `mode` = `general` | `sources` | `records`, `used_records`, `retrieved_sources`, `truncated`), `verified` (`answer`, `evidence`, `category` - the router's own verified/retrieved text the AI text is built on) and `ai_status` (`state` = `used` | `unavailable` | `limit` | `withheld` | `not_used` | `needs_sign_in`, `reason`, `message`). New `evidence.level` values: `ai_sources`, `ai_records`; `general_ai` now also covers conversational general answers. Failures never change the HTTP status: the built-in answer is returned with an `ai_status` message. Full description, cost and privacy: `docs/V7_AI_ASSISTANT.md`.
