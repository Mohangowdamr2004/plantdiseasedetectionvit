# Architecture

This supersedes the intent in `docs/ARCHITECTURE_CORRECTIONS.md` where noted (§6).

## 1. System overview

```mermaid
flowchart LR
    U[User / browser] --> R[React app<br/>frontend-react]
    R -- "/api/* (JSON, multipart)" --> F[Flask REST API<br/>backend/app.py]
    subgraph Backend
      F --> V[image_utils<br/>validation]
      V --> P[prediction_service]
      P --> M[(model_registry<br/>lazy loading)]
      M --> ViT[ViT-B/16<br/>HF safetensors]
      M --> MB[MobileNetV2<br/>.pt]
      M --> CN[Custom CNN<br/>.pt]
      P --> RC[recommendation_service]
      F --> CB[chatbot_service<br/>TF-IDF retrieval]
      RC --> KB[(knowledge_base/*.md<br/>disease_description.json)]
      CB --> KB
      F --> H[(history.db<br/>SQLite)]
    end
    M -. checkpoints .-> ML[ml/**/runs/*]
```

Inference flow (spec item 8 of the architecture note): React → Flask route → validator → preprocessing → model →
recommendation lookup → JSON → React result page. The recommendation lookup is keyed by the predicted class and **never feeds
back into the prediction**. The text chatbot shares no code path with the image models.

### Mapping to the "Plantify Application – Combined Architecture" diagram

| Diagram block | Implementation | Status |
|---|---|---|
| Frontend (React): Image Drop In/Upload, Result Page, Chatbot Interface | `frontend-react/src/pages/Detect.jsx`, `Results.jsx`, `Assistant.jsx` | done |
| Backend (Flask) → Preprocess Array → `Disease.h5` | `backend/utils/image_utils.py` → `prediction_service.py` → model registry. **Format change:** the three image models are not one `.h5` (a ViT cannot be stored in Keras `.h5`); ViT = HF `safetensors` dir, MobileNetV2/CNN = `.pt` | done |
| Backend → Preprocess Query Text → `Chatbot.h5` | `ml/chatbot/text.py` (normalise, entity-mask, tokenise) → `ml/chatbot/intent_model.py` (bi-GRU) → `backend/services/chatbot_service.py` (retrieval). Separate from the image path | done (GRU trained on **synthetic** data) |
| Model Training: MobileNetV2, ViT, CNN on PlantVillage | `ml/common/train_classifier.py`, `ml/vit/train_vit.py` | see `docs/RESULTS.md` |
| Model Training: RNN on **KCC dataset** | `ml/chatbot/train_intent_gru.py` on a synthetic template corpus. **KCC data is not available**, so this is *not* a KCC model | partial — see `docs/KNOWN_ISSUES.md` |

## 2. Repository layout

```
backend/                REST API (new)       routes/ services/ utils/ config.py app.py model_registry.json
frontend-react/         React + Vite UI (new)
ml/
  data/                 manifest.csv, class_mapping.json, prepare/validate/audit scripts
  common/               dataset access, labels, evaluation helpers, generic trainer, checkpoint IO
  vit/                  ViT-B/16 model, trainer, attention-rollout explainability   (existing, extended)
  mobilenet/ cnn/       model definitions (new)
  chatbot/              text preprocessing, bi-GRU intent model, synthetic corpus builder, trainer (new)
  evaluation/           evaluate_model.py, compare_models.py, make_results_md.py (new)
  reports/              dataset + split reports; eval/<run>/{metrics.json,confusion_matrix.png}; model_comparison.json
legacy_flask_app/       original Flask + Streamlit app, RAG, knowledge base, users.db  (preserved, untouched)
MP_dataset/             images (read-only)
tests/                  pytest suite (backend + ML plumbing + chatbot)
docs/                   documentation
backups/                pre-mission snapshot with SHA-256 manifest
```

## 3. Models

All three share: the same 36-class mapping (`ml/data/class_mapping.json`), the same train/val/test manifest, the same
class-imbalance handling (sqrt-inverse-frequency loss weights from the *train* split), label smoothing 0.1, AdamW + cosine
schedule with warm-up, gradient clipping, validation-based checkpoint selection and the same test evaluator.

| | ViT-B/16 | MobileNetV2 | Custom CNN |
|---|---|---|---|
| Code | `ml/vit/vit_model.py`, `train_vit.py` | `ml/mobilenet/mobilenet_model.py` | `ml/cnn/cnn_model.py` |
| Trainer | `ml.vit.train_vit` | `ml.common.train_classifier --arch mobilenetv2` | `ml.common.train_classifier --arch cnn` |
| Weights at start | `google/vit-base-patch16-224` (ImageNet-21k → 1k), **fine-tuned** | torchvision `IMAGENET1K_V2`, **fine-tuned** | random init, **from scratch** |
| Head | new `Linear(768, 36)` | `Dropout(0.3) → Linear(1280, 36)` | GAP → Dropout → `Linear(256,128)` → ReLU → Dropout → `Linear(128,36)` |
| Input | 224², mean/std 0.5 | 224², ImageNet mean/std | 128², mean/std 0.5 |
| Backbone | 12 transformer layers, 16×16 patches, 85.8 M params | inverted residuals, ≈2.3 M params | 5 × (2×[Conv3×3-BN-ReLU] + MaxPool), 2.39 M params |
| Checkpoint | HF directory (`config.json`, `model.safetensors`, `preprocessor_config.json`, `class_mapping.json`, `vit_meta.json`) | single `.pt` (`ml/common/checkpoint.py`) | single `.pt` |
| Explainability | attention rollout | — | — |

Parameter counts for ViT and the CNN are printed by the training scripts (85,826,340 and 2,391,428); the MobileNetV2 count is
recorded in its `training_summary.json` when trained.

## 4. Backend design

* **Application factory** `backend.app.create_app(overrides)`; services are created once and stored in
  `app.extensions["plantify"]`. Routes are thin blueprints.
* **Model registry** (`backend/model_registry.json`) maps API keys → checkpoint paths. A model is *available* iff its checkpoint
  exists; loading is lazy and guarded by a lock; a checkpoint whose class order differs from `class_mapping.json` is refused.
  Missing models return HTTP 503 `model_unavailable` — the API never substitutes another model silently.
* **Uploads** are validated (extension, Pillow `verify`, allowed format, min size, pixel budget, size limit 8 MB) and decoded
  in memory: no temporary files are written.
* **Preprocessing parity**: `prediction_service` uses the same resize/normalise transform as the evaluator.
* **Chatbot**: bi-GRU intent model (optional, loaded if its checkpoint exists) + knowledge-base TF-IDF retrieval with entity scoping (crop/disease/diagnosis), intent→section routing, relevance
  floors and a fallback; see `docs/API_DOCUMENTATION.md` §chatbot and `tests/test_chatbot.py`.
* **History**: SQLite, parameterised queries, anonymous client-id partition, labels only (no images).
* **Security-relevant defaults**: no hard-coded secret, debug off, CORS limited to the Vite dev origins, JSON errors without
  stack traces.

## 5. Frontend design

React 18 + React Router 6 + Recharts, built with Vite. The browser talks only to `/api/*` (dev proxy → Flask). All data comes from
the API; if the backend is unreachable pages show a "Backend unavailable" error with retry. Pages: Home, Detect, Results,
Models (comparison), Assistant, History, About, plus the camera route `/capture` (the same page as Detect with the camera tab selected).

### 5b. Reviewer-feedback features: how a prediction response is composed

```
image (upload or camera capture)  ->  POST /api/disease/predict (unchanged contract: field 'image', 'model', 'explain')
   PredictionService.predict
     |- classifier (vit | mobilenetv2 | cnn | vit_legacy)  -> top-k, confidence   (unchanged; same preprocessing as the evaluation)
     |- confidence_label / confidence_note / confidence_calibrated=false              (required wording)
     |- RecommendationService.get       -> flat legacy fields (kept for compatibility)
     |- RecommendationService.structured -> nine-part guidance, each field {origin, source document+section} or 'unavailable'
     |- ComparisonService.build         -> healthy/diseased status + ReferenceService (verified healthy example of the same crop,
     |                                     or 'no reference: dataset has no healthy class') + verbatim knowledge-base differences
     '- explainability_service.explain (only when explain=true; never feeds back into the prediction)
           ViT -> attention rollout (ml/vit/vit_explainability.py)    MobileNetV2 / CNN -> Grad-CAM (last conv feature map)
           -> original, RGBA heat layer (alpha = influence) and overlay, all at the same pixel size
GET /api/reference/healthy/<crop_key>  -> the reference photograph (only hash-verified files from backend/reference_images/)
```

* **Healthy references** (`ml/evaluation/build_healthy_references.py`): per crop, the held-out test image whose dataset label is healthy and that all four evaluated models predicted as that healthy class, choosing the highest minimum confidence of the three models trained here (deterministic, reproducible from `predictions.csv`, asserted by a test). Files are copied byte-for-byte; SHA-256 is recorded and re-checked when the backend starts; a tampered file is not served. They are dataset examples, not certified disease-free plants and not field photographs.
* **Explanations** are two different real techniques, shown with their names: attention rollout needs the transformer's attention matrices (ViT only); Grad-CAM uses gradients of the predicted class score w.r.t. the last convolutional feature map. Neither is a segmentation. The legacy code's bounding-box 'affected region' extraction is deliberately not used.
* **Guidance provenance:** the knowledge base (36 Markdown documents) and `disease_description.json` are the only sources; they are project-authored without literature citations and the response says so. The legacy `recommendation_engine.py` / `rag_engine.py` logic (label -> JSON entry, label -> KB document, section extraction) was already ported into `RecommendationService` / `KnowledgeBase` earlier; the legacy files themselves are untouched.
* **Camera:** `CameraCapture.jsx` ports the working idea of the legacy `capture.html` (rear-camera hint, canvas -> JPEG, stop tracks) and adds the explicit error states, retake, and release on unmount / `pagehide`.

### 5c. Image validation and out-of-distribution (OOD) handling

Every upload is validated **before** a prediction may be shown as a diagnosis. Three different quantities are kept strictly apart:

| Quantity | Question it answers | Where it comes from |
|---|---|---|
| Classification confidence | how strongly does the model score its best class, *assuming* this is a supported leaf? | softmax of the classifier (shown as "Prediction confidence"); a temperature-scaled version is used internally |
| OOD / validity | does this image resemble the supported leaf photographs at all? | separate detectors (below) — high confidence never rescues an out-of-domain image |
| Disease severity | how much of the plant is affected? | **not measured by anything in Plantify** |

```
upload ─> image_utils (decode, size/format limits) ──fail──> HTTP 400  state VALIDATION_ERROR (+ retrieval guidance)
       └> classifier forward pass (ONE pass: logits + penultimate embedding via a hook on `classifier`)
            ValidationService.validate(image, logits, embedding)             -> ml.ood.decision.decide(...)
              1 quality        min side / sharpness (ml/ood/quality.py)                         -> LOW_QUALITY_IMAGE
              2 plant present  zero-shot CLIP ViT-B/32 (ml/ood/plant_presence.py)               -> NON_PLANT_IMAGE
              3 domain / OOD   embedding distance of the SELECTED model (Mahalanobis / prototype / energy ...)
                                                                                                -> UNSUPPORTED_CROP (still leaf-like) / OUT_OF_DISTRIBUTION
              4 uncertainty    temperature-scaled top-1 probability                             -> UNCERTAIN_PREDICTION
              5 accepted                                                                        -> HEALTHY_PREDICTION / SUPPORTED_PREDICTION
            accepted        -> prediction, comparison, structured guidance, optional heat-map (as before) + validation block
            not accepted    -> prediction = null, no recommendation / comparison / heat-map, GuidanceService: why, what to do,
                               capture guidance (backend/guidance/image_capture.md), supported crops (from the knowledge base),
                               and for UNCERTAIN_PREDICTION unconfirmed candidates compared with knowledge-base text
```

* **One decision function.** `ml/ood/decision.py::decide` is used both by the backend and by the offline evaluation (`ml/ood/evaluate_pipeline.py`), so the reported error rates are those of the rules actually applied.
* **Fitted, not hand-picked.** Per model, `ml/ood/evaluate_ood.py` fits class statistics on a stratified train subset, temperature-scales on the validation split, compares OOD methods (softmax, max-logit, energy, Mahalanobis, cosine prototypes) on the **dev half** of a separate unrelated-image collection, and sets every threshold by a stated rule (highest validation retention keeping dev false acceptance ≤ 5 %; 1st percentile of calibrated confidence among correct validation predictions). The quality thresholds come from degradation experiments (`ml/ood/quality_study.py`). Outputs: `backend/validation_artifacts/` (config + detector arrays) and `ml/reports/ood/*.json`.
* **Bound to the checkpoint.** The config records each classifier checkpoint's SHA-256. A detector is used only with the exact weights it was fitted on; otherwise the response says `validation.performed = false` and the prediction is explicitly marked unverified (this also keeps the random-weight test fixtures unaffected). `PLANTIFY_VALIDATION=off` disables validation.
* **Evaluation data.** PlantVillage train/val/test (unchanged split); unrelated images (flowers, animals, human faces, buildings, ground textures, leaves of unsupported crops) downloaded from public datasets into `ml/ood/collection/` (git-ignored, provenance in its manifest) with a deterministic dev/test half; PlantDoc field photographs as a probe. See `docs/VALIDATION_RESULTS.md` (generated) and `docs/TESTING_REPORT.md`.
* **Retrieval, not generation.** Guidance for rejected images reuses the preserved knowledge base through `KnowledgeBase` (the port of the legacy `rag_engine.py`) and `RecommendationService`: supported crops/conditions and candidate comparisons are verbatim knowledge-base text with citations; image-capture guidance is project-authored *system* guidance (`origin: system_guidance`, not agronomy). The assistant answers "how do I photograph a leaf?" / "why was my photo rejected?" from the same cited document.
* **What it cannot do.** It does not prove that an image is a supported leaf, and it cannot tell an unsupported crop from a supported crop photographed differently (both end as UNSUPPORTED_CROP / OUT_OF_DISTRIBUTION). See `docs/KNOWN_ISSUES.md`.

### 5d. Image-aware, evidence-grounded analysis (`POST /api/disease/analyze`)

An **additional** path next to the single-model prediction (`/api/disease/predict` is unchanged). It looks at the photograph, runs all three trained classifiers, retrieves evidence, and
confirms a diagnosis only when independent evidence agrees.

```
upload / camera ─> image_utils (decode, limits) ──fail──> 400 VALIDATION_ERROR
   └> AnalysisService.analyze (backend/services/analysis_service.py)
        1 image analysis   min side, sharpness, brightness (ml/ood/quality.py);  CLIP ViT-B/32 zero-shot plant / leaf score + 512-d image embedding
        2 three classifiers ViT-B/16, MobileNetV2, custom CNN: ONE forward pass each (checkpoints unchanged) -> per-class scores, confidence,
                            temperature-scaled score, predicted crop + disease, model version, checkpoint SHA-256, held-out test accuracy (labelled as such)
        3 visual retrieval  query = CLIP embedding ++ ViT penultimate feature (1280-d, unit)  ->  Qdrant (embedded, local) collection `ref_images`
                            (2,188 labelled reference photographs: 1,080 laboratory + 1,108 real-world, thumbnails in backend/rag_store/thumbs)
        4 decision          ml/field/analysis_core.decide_state  (the SAME function the offline evaluation uses)
                              quality -> plant present -> domain gate (similarity to the references) -> two-tier verification:
                              laboratory-like photo : >=3/3 models agree AND >=90 % of the 5 nearest references carry the label AND calibrated score >= 0.99
                              real-world photo      : tier disabled (precision target not reached on development data) -> never CONFIRMED
        5 text retrieval    BAAI/bge-small-en-v1.5 (local) over 396 knowledge-base passages in Qdrant collection `kb_text`, filtered by the PREDICTED disease and a section
        6 response          CONFIRMED  : crop, disease, confidence, model table, verification, symptoms / treatment / prevention / monitoring with source file + section
                            UNCERTAIN  : no diagnosis; why, models that disagree, candidate comparison (identification text only), what to photograph, safe general care,
                                         the measured reliability of agreement on real-world photographs
                            REJECTED   : no diagnosis (LOW_QUALITY / NON_PLANT / UNSUPPORTED_CROP / OUT_OF_DISTRIBUTION) + guidance
```

* **Retrieval never classifies.** The candidate is the designated primary model's own prediction (chosen on development data). Retrieved reference photographs and knowledge-base passages only
  *verify* it (`verified` / `partially_verified` / `evidence_disagrees` / `insufficient_evidence`). A retrieved label never replaces the prediction, and the most frequently retrieved disease is never adopted.
* **No learning at run time.** RAG does not modify any weight, threshold or index. User feedback (below) is stored as *pending* and is never used automatically.
* **Local only.** Models, CLIP, bge-small and Qdrant run on the machine; no external API key or network call at inference time.
* **Three different numbers** are returned in `accuracy_context` and shown in separate panels: held-out model evaluation accuracy (lab test set), per-image prediction confidence, evidence verification status.
  The external real-world accuracy (`ml/reports/field/external_eval.json`) is attached to every response; the 95 % target is **not** reached (see `docs/FIELD_EVALUATION.md`).
* **Index build:** `python -m ml.rag.build_index` (reference photographs + knowledge base → `backend/rag_store/`). The embedded Qdrant directory is locked by one process, so tests and
  evaluation scripts use copies. Policy tuning (development data only): `python -m ml.field.tune_policy`; external evaluation: `python -m ml.field.evaluate_field`; report: `python -m ml.field.make_report`.
* **Feedback workflow (separate, auditable):** `POST /api/feedback` stores a *pending* report (never ground truth). Only a human reviewer with shell access can change its status
  (`python -m ml.feedback.review ...`); every action is appended to an audit table; `python -m ml.feedback.export_retraining_manifest` lists only verified-incorrect, consented, unmodified images and
  states the conditions for any future retraining. Nothing in the repository retrains from it.
* **Frontend:** `/analysis` page (`pages/Analysis.jsx`, `components/AnalysisPanels.jsx`), opened from Detect/Camera by choosing “Evidence-checked analysis”; the Models page shows the external field evaluation.

## 6. Differences from `ARCHITECTURE_CORRECTIONS.md`

| Planned | Implemented | Why |
|---|---|---|
| MobileNetV2 / CNN as Keras 3 `.keras` files | PyTorch `.pt` files | one training/eval stack; Keras adds a second backend to debug on a 4 GB GPU; independence of the three pipelines is unchanged |
| `/api/disease/predict?model=` | `POST /api/disease/predict` with form field `model` (query param also accepted) | same capability |
| `backend/model_weights/` holds weights | registry points into `ml/**/runs/` (directory kept for copied weights) | avoids duplicating 343 MB files |
| RNN trained on KCC data | bi-GRU question-intent classifier trained on a **synthetic** corpus (templates x knowledge-base names), feeding the retrieval assistant | no verified KCC data exists; the KCC part is **not** done |

## 5e. Two-model main workflow and one-command start (final run, 2026-11-16)

* **Main workflow = two models:** ViT-B/16 real-world v3 (`vit_rw_v3`, *primary*) and MobileNetV2 real-world v3 (`mobilenetv2_rw_v3`, *secondary*). `backend/model_registry.json`
  flags them `main_workflow: true` (`workflow: primary|secondary`) and the registry default is `vit_rw_v3`. `GET /api/models` returns only these two; `GET /api/models?all=1`
  also lists the preserved checkpoints (laboratory v1, v2, legacy reference, and the **archived Custom CNN**, `archived: true`). Nothing was deleted: every checkpoint is
  hash-recorded (`ml/reports/final_run/preserved_before_final_run.json`) and still loadable by key (`/api/disease/predict?model=cnn_rw_v3` works and carries the same gates).
* **Image-aware analysis** (`/api/disease/analyze`, profile v3, `backend/analysis_config_v3.json` → `"models": ["vit_rw_v3", "mobilenetv2_rw_v3"]`): both models run, their
  agreement is shown, and the CONFIRMED verdict is the unchanged v3 rule (quality gate → plant-presence gate → calibrated confidence of the **primary** model ≥ τ → the two
  veto-only safety gates). Because the rule uses only the primary model, removing the CNN from the model list changes no verdict. **Probabilities are not averaged** (the earlier
  soft-vote ensemble belongs to the v2 profile and is not served). Backups: `backend/*.pre_two_model.json`.
* **RAG** is the same for both models: the diagnosis context (the model's candidate class) scopes the knowledge-base retrieval; it never alters the prediction.
* **Launcher:** `start_plantify.bat` → `scripts/plantify_launcher.ps1` (backend `python -m backend.app` from `.venv-plantify`, health wait, Vite start, frontend wait, proxy check
  `http://localhost:5173/api/health`, browser, supervision, `stop_plantify.bat` for a safe stop). It refuses to start when port 5000 is held by the legacy Flask app or any
  foreign program, and when a Plantify backend / Vite of this project is already running it reuses it instead of starting a second copy.

## 5f. V6 (2026-11-16, night)
`/api/disease/analyze` decides with a validated fusion (`analysis_config_v3.json` -> `fusion`: weights 0.7 / 0.3 on temperature-scaled log-probabilities, flip-averaged view, threshold 0.9514, same two veto-only
gates) and returns `fusion`, per-model `own_confidence_rule`, `explanations` (one map per main model) and `quality_advice`. `POST /api/image/quality` is a model-free photo check (`backend/services/quality_service.py`,
`ml/ood/quality_v6.py`, thresholds in `backend/validation_artifacts/quality_advisory_v6.json`). The assistant gains a semantic unsupported-topic detector (`backend/rag_topic_detector.json`), evidence ids,
recorded provenance, conflict notes (`backend/kb_proposed_corrections.json`) and follow-ups. Rollback: `backups/pre_v6/`, `backend/analysis_config_v3.pre_v6.json`.
