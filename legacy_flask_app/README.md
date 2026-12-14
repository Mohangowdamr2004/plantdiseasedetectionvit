# Plant Disease Detection and Treatment Recommendation Using Deep Learning

## Official Project Identity

- College: SIDDAGANGA INSTITUTE OF TECHNOLOGY, TUMAKURU-572103
- University: Visvesvaraya Technological University, Belagavi
- Department: Department of Computer Science & Engineering
- Degree: Bachelor of Engineering (B.E.)
- Specialization: Computer Science & Engineering
- Project Title: Plant Disease Detection and Treatment Recommendation Using Deep Learning
- Academic Year: 2026-27
- Batch: Batch ID B66

## Project Team

1. JHENKAR S - 1SI23CS212
2. MOHAN GOWDA MR - 1SI23CS113
3. NANDA KUMAR - 1SI23CS119
4. LIKHITH D S - 1SI23CS099

## Project Guide

- Ms. YAMUNA H
- Assistant Professor
- Department of CSE
- Siddaganga Institute of Technology, Tumakuru-03

## Overview

This project is a Flask-based web application that uses deep learning for plant disease detection and treatment recommendation. It allows users to upload plant images, classify them using a Vision Transformer (ViT) model, and receive disease diagnosis, remedies, and preventive measures.

## Features

- Plant disease detection using a Vision Transformer (ViT), loaded directly via
  HuggingFace Transformers (not the high-level `pipeline()` helper) so the app
  can read the model's attention weights
- Image upload **or live browser camera capture**, on both the Analyze page
  (`/capture`) and the main dashboard (`/index`)
- An attention-rollout heatmap overlaid on your photo, showing which region
  of the leaf drove the prediction, plus one or more **affected-region crops**
  taken directly from the original photo wherever the model's attention is
  reliably localized (see "Attention heatmap & affected regions" below)
- Disease description, cause, treatment, and prevention outputs, loaded from
  an external JSON file (`disease_description.json`) rather than hardcoded
- User authentication and session-based access: plain email/password, hashed
  with Werkzeug (`generate_password_hash`/`check_password_hash`), no OTP and
  no outbound email of any kind
- Detection history tracking per user
- Landing, About, and Analyze pages, plus the existing dashboard/history
  pages, all responsive

## Tech Stack

- Frontend: Flask Templates, HTML, CSS, JavaScript
- Backend: Flask (Python)
- Model Inference: HuggingFace Transformers (ViT)
- Database: SQLite (Flask SQLAlchemy)
- Storage: Local temporary uploads for processing

## How It Works

1. The user uploads an image, or captures one live with their camera, on the Analyze page
   (`/capture`) or the dashboard (`/index`) -- both send the exact same request to `/detect`.
2. The Flask backend (`app.py`) saves it to a temp file (named with a per-request UUID) and calls
   `detection.detect_plant_diseases()`.
3. `preprocessing.py` validates the file (format, corruption, minimum size) and returns an RGB `PIL.Image`.
4. `model_inference.py` runs the ViT model -- this is **the prediction pipeline**: label, confidence,
   and everything that determines them (model weights, preprocessing, the forward pass) lives here
   and only here.
5. Still inside `predict()`, but strictly *after* the label/confidence are already final,
   `vit_explainability.py` is called to build the attention heatmap and extract the affected
   region(s) -- see below. A failure in this step is caught and logged; it never breaks the
   prediction response.
6. `recommendation_engine.py` maps the predicted label to cause/treatment/prevention text from
   `disease_description.json`.
7. The combined result is returned as JSON; the top result is also stored in the user's history.
   The frontend renders the original photo, the heatmap, the affected-region card(s), and the
   recommendation text.

### Attention heatmap & affected regions

`vit_explainability.py` holds all of the model's own model-attention-based explainability logic,
deliberately kept in its own module, separate from `model_inference.py`'s prediction pipeline --
everything in it runs *after* a prediction and reads the same forward pass's attention output, but
none of it can feed anything back into the classifier (see that file's module docstring).

- `generate_vit_attention()` re-derives the per-patch attention via **Attention Rollout**
  (Abnar & Zuidema, 2020): the per-layer attention matrices are combined, accounting for each
  layer's residual connection, into one matrix describing how much the final classification (the
  `[CLS]` token) ultimately attended to each image patch.
- `create_attention_heatmap()` upsamples that per-patch score to the photo's resolution, colorizes
  it, and blends it over the original image -- returned as a `PIL.Image`.
- `extract_affected_region()` crops the diseased-looking region(s) **directly from the original
  photo** (never from the heatmap) wherever a cluster of attention clears both an adaptive
  per-image threshold and a minimum-size/reliability check; if attention is too diffuse to trust a
  specific location, it returns `None` and the results page shows "Affected region could not be
  localized reliably" instead of a misleading crop.
- `save_attention_visualization()` / `save_affected_region()` additionally persist these images to
  `static/generated/attention_heatmap_<id>.jpg` / `static/generated/affected_region_<id>.jpg`
  (`<id>` is a UUID per upload, reused from the temp-file name) -- on top of, not instead of, the
  base64 versions embedded directly in the JSON response that the existing frontend JS already
  renders inline.

## Project Structure

```text
/app.py                     # Main Flask backend + routes
/detection.py                # Orchestrates preprocessing -> model_inference -> recommendation_engine
/preprocessing.py            # Image format/size/corruption validation
/model_inference.py          # ViT loading + PREDICTION ONLY (label, confidence)
/vit_explainability.py       # Heatmap + affected-region extraction (separate from prediction)
/recommendation_engine.py    # Disease label -> cause/treatment/prevention lookup
/disease_description.json    # Disease information mapping (edit this, not the .py files)
/templates/                  # HTML templates (landing, about, capture, index/dashboard, auth, history, ...)
/static/css/main.css         # Shared styles for the landing/about/capture pages
/static/generated/           # Per-request heatmap/affected-region JPEGs (gitignored, regenerated each run)
/temp/                       # Temporary uploaded images (deleted right after inference)
/logs/app.log                 # Application logging
```

## Pages

- `/` &mdash; public landing page (redirects straight to the dashboard if already signed in)
- `/about` &mdash; project identity, pipeline explanation, team credits
- `/signin`, `/signup` &mdash; authentication (email + password only; no OTP, no email sent)
- `/capture` &mdash; upload or camera-capture a leaf photo, see the prediction + heatmap (requires sign-in)
- `/index` &mdash; main dashboard; same upload-or-camera-capture flow as `/capture`, styled to match
  the existing dashboard cards (requires sign-in)
- `/history` &mdash; past detections for the signed-in user

## Authentication

Plain email + password, no OTP or email verification of any kind:

- **Signup** (`/signup`): Name, Email, Password, Confirm Password. Server-side
  checks: all fields present, valid email format, password at least 8
  characters (`app.MIN_PASSWORD_LENGTH`), passwords match, and the email isn't
  already registered (checked both before insert and via the database's
  `unique=True` constraint + `IntegrityError` handling, so two simultaneous
  signups for the same email can never create two rows). On success, redirects
  to the login page &mdash; it does **not** log the new user in automatically.
- **Login** (`/signin`): looks up the account by email; "No account found.
  Please sign up first." if it doesn't exist, "Incorrect email or password."
  if the hash doesn't match `werkzeug.security.check_password_hash`. On
  success, stores only `session["user_id"]` (the integer primary key, not the
  email) and redirects to the dashboard.
- **Logout** (`/logout`, `/api/logout`): `session.clear()` &mdash; every
  session key is dropped, not just the login marker.
- **Protected routes** (`/capture`, `/index`, `/history`): check
  `"user_id" in session` and redirect to `/signin` if absent.

A matching JSON API exists at `/api/signup`, `/api/signin`, `/api/logout`,
`/api/session` for any non-browser client, with the same validation rules.

## Known Assumptions & Placeholders

- **Password strength rule**: minimum 8 characters only
  (`app.MIN_PASSWORD_LENGTH`) &mdash; enough for a capstone demo; swap in a
  real strength check (mixed case/digits, a library like `zxcvbn`, etc.) if
  the evaluation rubric expects more.
- **Attention-highlight threshold**: the heatmap highlights the top 25%
  most-attended patches, restricted to the single largest connected region
  (`vit_explainability.HIGHLIGHT_PERCENTILE`) &mdash; this is the model's own
  attention, not a certified pixel-level lesion mask; tune once real
  evaluation photos are available.
- **Affected-region reliability gate**: a region is only reported if the raw
  attention's coefficient of variation clears
  `vit_explainability.MIN_ATTENTION_COEFFICIENT_OF_VARIATION` (0.18, measured
  empirically against this checkpoint) -- below that, attention is judged too
  uniform/diffuse to localize anything, and the results page shows "Affected
  region could not be localized reliably" instead of a misleading crop.
- **Generated files aren't cleaned up automatically**: every `/detect` call
  writes a new heatmap/affected-region JPEG to `static/generated/`, named by
  that request's UUID; nothing currently deletes old ones. Fine for a
  capstone demo session, but add a cleanup job (e.g. delete files older than
  N hours) before any longer-lived deployment.
- **Model checkpoint**: `model_inference.py` still points at the public
  `Abhiram4/PlantDiseaseDetectorVit2` checkpoint the project already used.
  `# TODO` comments in that file mark where to swap in a checkpoint the team
  fine-tunes themselves.
- **Minimum image size**: images under 64px on a side are rejected
  (`preprocessing.MIN_DIMENSION_PX`) &mdash; a placeholder threshold, tune it
  against real evaluation photos.
- **Languages**: the Analyze page offers English/Hindi/Kannada, but a
  translation only appears if `disease_description.json` has a matching
  `Description_hi` / `Description_kn`-style key for that disease; otherwise
  it falls back to the English text.
- **Camera capture** requires a secure context (HTTPS, or `localhost` during
  development) &mdash; a browser restriction on `getUserMedia`, not something
  this app can work around.
- This build keeps the existing flat repository layout (`app.py` at the
  root, no `backend/`/`frontend/` split) rather than restructuring into
  separate folders.
- **`users.db` schema migration**: the `User` model gained a `name` column
  when signup was simplified. `app.py` adds it automatically on startup via
  `ALTER TABLE user ADD COLUMN name` if it's missing, so an existing
  `instance/users.db` (with real accounts/history already in it) keeps
  working without deleting the database &mdash; existing accounts just have
  no name on file until they'd sign up again.

## How to Run Locally

```bash
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
python app.py
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for more details.
