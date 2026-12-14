# Plantify — AI-powered plant disease detection and agricultural assistance

Classify a leaf photo into one of **36 crop/disease classes** with two independently trained deep-learning models in the main workflow
(**ViT-B/16** — primary, **MobileNetV2** — secondary; a custom CNN was also trained and is preserved but archived), see treatment/prevention guidance, ask a source-grounded agricultural
assistant, review your history, and compare the models on a held-out test set.

> **Honesty notes** — Accuracy figures live only in [`docs/RESULTS.md`](docs/RESULTS.md) and are generated from real evaluation runs.
> ViT-B/16 and MobileNetV2 are *fine-tuned* from public pre-trained weights; only the CNN is trained from scratch. The
> Kisan-Call-Centre dataset is **not available**, so the RNN (GRU) chatbot component is trained on a clearly-labelled *synthetic* corpus instead. See [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md).

Status of every phase: [`PROJECT_STATUS.md`](PROJECT_STATUS.md).

> Latest run (V7, 2026-11-17): [`docs/V7_FINAL_REPORT.md`](docs/V7_FINAL_REPORT.md) - original 14 crops / 36 classes verified end to end, five result tiers (Confirmed / Probable / Uncertain / Possibly unsupported / Unsuitable), real-photograph results split by collection, camera-degradation robustness, assistant upgrades; the 90 % real-world target is still **not** reached (about 78 % on the development set). Previous run (V6): [`docs/V6_IMPROVEMENT_REPORT.md`](docs/V6_IMPROVEMENT_REPORT.md).
Latest improvement run (V6): [`docs/V6_IMPROVEMENT_REPORT.md`](docs/V6_IMPROVEMENT_REPORT.md) - validated two-model fusion, photo-quality advice, stronger refusal of unsupported questions; the 90 % real-world target is still not reached.

Demo and viva material: [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md) · security review: [`docs/SECURITY_REVIEW.md`](docs/SECURITY_REVIEW.md).

## Repository map

| Path | What |
|---|---|
| `backend/` | Flask REST API (new) |
| `frontend-react/` | React + Vite web app (new) |
| `ml/` | data tools, ViT / MobileNetV2 / CNN code, training, evaluation, reports |
| `legacy_flask_app/` | original Flask + Streamlit app, knowledge base, RAG (preserved untouched) |
| `MP_dataset/` | 64k leaf images (not in git) |
| `tests/` | pytest suite · `frontend-react/src/test` Vitest suite |
| `docs/` | architecture, datasets, training, API, testing, known issues, results, security review, demo guide |
| `backups/` | pre-development snapshot with SHA-256 hashes |

## Requirements
Windows/Linux, Python 3.11, Node ≥ 18 (22 tested). The Python environment is **`.venv-1`**, defined completely by the root **`requirements.txt`** (torch 2.6.0+cu118,
torchvision 0.21.0, transformers 4.44.2, scikit-learn, pandas, qdrant-client, Flask, flask-cors, argon2-cffi, pytest, …). GPU optional (inference works on CPU).
`START_PLANTIFY.bat` creates/repairs `.venv-1` and installs `requirements.txt` by itself (first time ≈ 3 GB download); by hand:
`py -3.11 -m venv .venv-1` then `.venv-1\Scripts\python.exe -m pip install -r requirements.txt`. Self-check: `.venv-1\Scripts\python.exe scripts\check_env.py`.
(The older `.venv-plantify` is kept untouched as a fallback; the commands further down that mention it work with `.venv-1` too.)

## Run it

**One command (Windows):** double-click **`START_PLANTIFY.bat`** (or run `.\START_PLANTIFY.bat` in a terminal opened in this folder). It checks Python 3.11, `.venv-1` and Node/npm
(installing only what is missing), starts the Flask backend (`python -m backend.app`, never the legacy app), waits for `/api/health`, starts React/Vite, waits for
`http://localhost:5173`, **verifies a request from the frontend origin reaches the backend** (`/api/health` through port 5173), opens the browser and keeps both processes supervised.
Press **Q** (or Ctrl+C) in its window — or just close it — to stop everything; **`STOP_PLANTIFY.bat`** stops only what the launcher started (it never touches other Python/Node programs).
A second double-click while it runs does not start a second copy. Logs: `logs/backend.err.log`, `logs/frontend.err.log`. If a port is held by a foreign program it stops with a message
instead of guessing. The launcher runs in **local development mode** (`PLANTIFY_ENV=development`, non-secure cookies, a persistent per-computer dev secret in `.run/`); it never modifies `backend/.env`.
Details: `scripts/plantify_launcher.ps1`. Verify a running stack end to end (real models, real sign-up/sign-in/analysis/history/settings/assistant/delete): `.venv-1\Scripts\python.exe scripts\smoke_test.py`.

Manual alternative: double-click `start_backend.bat`, then `start_frontend.bat`.

**1. Backend** (from the project root; CPU or GPU is picked automatically, override with `PLANTIFY_DEVICE=cpu`)

```powershell
$env:PLANTIFY_ENV = "development"; $env:PLANTIFY_COOKIE_SECURE = "0"     # local http run (backend/.env may say production)
.venv-1\Scripts\python.exe -m backend.app
# -> http://127.0.0.1:5000/api/health
```
macOS/Linux: `.venv-1/bin/python -m backend.app`.

**2. Frontend** (second terminal)

```powershell
cd frontend-react
npm install          # first time only
npm run dev          # -> http://localhost:5173   (proxies /api to 127.0.0.1:5000)
```
Open **http://localhost:5173** (use `localhost`, not `127.0.0.1`). Production build: `npm run build` (output in `frontend-react/dist`;
set `VITE_API_BASE` if the API is on another origin and add that origin to `PLANTIFY_CORS_ORIGINS`).

A model is selectable only if its checkpoint exists; otherwise the UI says "not trained yet" and the API returns 503.
`vit_legacy` (the legacy third-party checkpoint) is always present as a labelled reference.

## Train and evaluate (offline steps)
See [`docs/MODEL_TRAINING.md`](docs/MODEL_TRAINING.md). Short version:

```powershell
.venv-plantify\Scripts\python.exe -m ml.vit.train_vit --run-name vit_b16_v1 --epochs 3 --batch-size 4 --grad-accum 8 --workers 4
.venv-plantify\Scripts\python.exe -m ml.common.train_classifier --arch mobilenetv2 --run-name mnv2_v1 --epochs 8 --batch-size 24
.venv-plantify\Scripts\python.exe -m ml.common.train_classifier --arch cnn --run-name cnn_v1 --epochs 20 --batch-size 64
.venv-plantify\Scripts\python.exe -m ml.evaluation.evaluate_model --model vit --checkpoint ml\vit\runs\vit_b16_v1\best --name vit_b16_v1
.venv-plantify\Scripts\python.exe -m ml.evaluation.compare_models
```

## Test

```powershell
.venv-plantify\Scripts\python.exe -m pytest tests -q          # backend, chatbot, ML plumbing (CPU)
cd frontend-react; npm test; npm run build                     # React tests + production build
```
Experiment audit (recomputes every reported metric): `.venv-plantify\Scripts\python.exe -m ml.evaluation.audit_results`.
Real-browser check (backend and `npm run dev` running): `cd frontend-react; node qa/browser_qa.mjs <output-dir> <leaf-image>` (needs Microsoft Edge or set `EDGE_PATH`).
Details and recorded outcomes: [`docs/TESTING_REPORT.md`](docs/TESTING_REPORT.md).

## Reviewer-feedback features (implemented on top of the existing app; no model was retrained)

| # | Requirement | Status | Where |
|---|---|---|---|
| 1 | Healthy-vs-diseased comparison | **done** — healthy/diseased status, disease name, prediction confidence, side-by-side with a verified healthy *reference example* of the same crop (12 crops; Orange and Squash have no healthy class and say so), knowledge-base text for the visible differences, reference clearly labelled "not your photo" | `backend/services/comparison_service.py`, `backend/reference_images/`, `ml/evaluation/build_healthy_references.py`, `ResultPanels.jsx` |
| 2 | Live camera capture | **done** — permission request, preview, capture, retake, upload alternative, same prediction API, graceful denied/unsupported/insecure/no-camera/in-use states, stream released on leaving; route `/capture` | `frontend-react/src/components/CameraCapture.jsx`, `pages/Detect.jsx` |
| 3 | Highlight regions that influenced the prediction | **done, with limits** — original and overlay side by side, opacity slider; attention rollout (ViT, existing `ml/vit/vit_explainability.py`) and Grad-CAM (MobileNetV2, CNN). **Not a lesion segmentation**; no infected-area percentage; exact boundaries would need a separately trained, validated segmentation model and pixel-level annotations (not available) | `backend/services/explainability_service.py`, `ResultPanels.jsx` |
| 4 | Detailed, source-labelled treatment recommendations | **done** — the nine-part structure, every field labelled with its source document/section; missing information is stated; general guidance kept separate; no dosages | `backend/services/recommendation_service.py`, `ResultPanels.jsx` |
| 5 | Correct confidence wording | **done** — "Prediction confidence: XX%" plus the required explanation; never severity, never a calibrated probability | `prediction_service.py`, `ResultPanels.jsx` |
| 6 | All three models still work | **done** — ViT-B/16, MobileNetV2, custom CNN (and the legacy reference) predict and explain; the method used is shown per model; no fake heatmaps | tests + browser run |

Evidence for each is in [`docs/TESTING_REPORT.md`](docs/TESTING_REPORT.md) (backend 225 tests, frontend 65, real-browser 59 + 58 + 18 checks); limitations in [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md).
Camera access needs `http://localhost` or HTTPS (browser rule); elsewhere use the upload tab or the phone-camera button.

## Image validation and out-of-distribution handling

Every upload is checked **before** a prediction may be shown as a diagnosis: readability → quality (resolution, sharpness) → plant presence (pretrained zero-shot CLIP, unmodified) → resemblance to the supported leaf photographs (embedding-distance detector fitted per classifier) → calibrated uncertainty. The response is one of eight explicit states
(`SUPPORTED_PREDICTION`, `HEALTHY_PREDICTION`, `LOW_QUALITY_IMAGE`, `NON_PLANT_IMAGE`, `UNSUPPORTED_CROP`, `OUT_OF_DISTRIBUTION`, `UNCERTAIN_PREDICTION`, `VALIDATION_ERROR`); the UI shows each differently and a failed image gets **no disease label**, only retrieved guidance (supported crops, how to photograph a leaf).
Measured on held-out data: 0.3–0.8 % of 595 unrelated photographs accepted as a diagnosis, 2.6–5.7 % of supported PlantVillage leaves rejected — but only 7–9 % of real field photographs of supported crops are accepted. It reduces, and does not eliminate, wrong diagnoses; it is not a guarantee. Details: [`docs/VALIDATION_RESULTS.md`](docs/VALIDATION_RESULTS.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) §5c, [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) #30–40.
Classification confidence, OOD detection and disease severity are three different things; severity is not measured.
Re-run the evaluation (downloads public datasets once): `python -m ml.ood.build_ood_collection`, `extract_features`, `extract_clip`, `evaluate_ood --write-artifacts`, `quality_study`, `evaluate_pipeline`, `make_validation_report`. `PLANTIFY_VALIDATION=off` disables the checks. On a fresh machine the CLIP weights (~600 MB) are downloaded once from the Hugging Face Hub.

## Image-aware, evidence-grounded analysis (additional mode)

Choose **Evidence-checked analysis** on the Detect / Camera page (or `POST /api/disease/analyze`). Plantify then looks at the photograph (quality, plant presence, similarity to reference photographs), runs **all three trained models**
(ViT-B/16, MobileNetV2, custom CNN: preserved checkpoints), compares them, retrieves similar reference photographs (CLIP + ViT image embeddings in a local Qdrant index) and knowledge-base passages (local bge-small text embeddings),
and **confirms a diagnosis only when the evidence agrees**. Otherwise it says why it is uncertain (which models disagree, what extra photograph is needed, safe general plant care) or refuses (rejected image). Everything runs locally; no API key.
RAG only *verifies* the model's prediction: it does not classify images, never replaces a prediction with a retrieved disease and does not change any model weight.
Three numbers are kept apart in the UI: **held-out model accuracy** (laboratory test set, 99.6–99.8 %), **per-image prediction confidence**, and **evidence verification status**.
**Measured on independent real-world photographs the primary model reaches only 36.7 %; the 95 % target was NOT reached** and real-world photographs are not auto-confirmed — see [`docs/FIELD_EVALUATION.md`](docs/FIELD_EVALUATION.md).
Reports of wrong predictions are stored as *pending* and reviewed by a human on the command line (`python -m ml.feedback.review`); nothing retrains automatically.
Build / evaluate: `python -m ml.rag.build_index`, `ml.field.tune_policy`, `ml.field.evaluate_field`, `ml.field.make_report`. Tests: 271 pytest, 83 Vitest, `node qa/browser_qa_analysis.mjs <out> <repo-root>`.

## API at a glance
`GET /api/health` · `GET /api/models` · `POST /api/disease/predict` · `POST /api/chatbot/ask` · `GET|DELETE /api/history` ·
`GET /api/model/performance` · `GET /api/reference/healthy[/<crop_key>]` · `POST /api/disease/analyze` · `GET /api/model/external-evaluation` · `POST|GET /api/feedback` — full reference in [`docs/API_DOCUMENTATION.md`](docs/API_DOCUMENTATION.md).

```bash
curl -X POST http://127.0.0.1:5000/api/disease/predict -F "image=@leaf.jpg" -F "model=vit" -F "explain=true"
curl -X POST http://127.0.0.1:5000/api/chatbot/ask -H "Content-Type: application/json" -d '{"question":"How can I prevent tomato late blight?"}'
```

## Limitations (short)
Lab-condition training images (field accuracy unknown) · no non-leaf rejection · single seed/split · assistant limited to its
36-document knowledge base and never gives dosages · no authentication in the new API. Full list: `docs/KNOWN_ISSUES.md`.
The original application remains runnable from `legacy_flask_app/` (see its README).

## Accounts and sign-in (V7 premium)
Plantify has real accounts: **register with a full name, username, email address and password; sign in with your username or email and your password** (Argon2id-hashed, rate-limited, optional "Remember me"). There are no one-time codes, no verification emails and no phone numbers: Plantify sends no email or SMS at all. Personal dashboard, saved results, assistant conversations, profile (edit name, username, email, photo, preferences; change password; delete the account) and an administration page sit behind the session. Full description: `docs/V7_CREDENTIAL_AUTHENTICATION.md`.
* Setup: nothing to configure for local use. For a deployment copy `backend/.env.example` to `backend/.env` and set `PLANTIFY_ENV`, `PLANTIFY_SECRET_KEY` (64+ random characters), HTTPS (`PLANTIFY_COOKIE_SECURE=1`) and `PLANTIFY_CORS_ORIGINS`. There is no mail / SMTP setting. The only added dependency is `argon2-cffi` (`pip install -r backend/requirements.txt`).
* Forgotten password: there is **no automatic recovery** (no email is sent). The administrator runs `python -m backend.auth.cli set-password --username <name>` after checking the person's identity. The same command gives accounts from the earlier one-time-code release their first password.
* First administrator: sign up in the app, then `python -m backend.auth.cli make-admin --username <name>`.
* Database: the same SQLite file as before, evolved by `python -m backend.db.migrate up` (automatic at start); backups `python -m backend.db.backup`. Reports: `docs/V7_*_REPORT.md`, `docs/V7_DATABASE_ARCHITECTURE.md`.
