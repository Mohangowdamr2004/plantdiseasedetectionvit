# PLANTIFY — Project Status

> **V7 insights (19 Nov 2026):** clickable disease-information links for all 36 classes, an individual graphical report for every saved detection, an analytics page, and an assistant router (own data / disease knowledge base / plant-care guides / general). Models, fusion, thresholds and authentication unchanged. See [`docs/V7_INSIGHTS.md`](docs/V7_INSIGHTS.md).

> **V7 (17 Nov 2026) is the current state — start with [`docs/V7_FINAL_REPORT.md`](docs/V7_FINAL_REPORT.md).** Served fusion with centre-crop views (80.25 % development accuracy, 70.9 % on collections never seen in training; the 90 % real-world target is NOT reached), five result tiers, assistant upgrades, rewritten deck and viva notes. Limits: [`docs/V7_KNOWN_LIMITATIONS.md`](docs/V7_KNOWN_LIMITATIONS.md); verification: [`docs/V7_TESTING_REPORT.md`](docs/V7_TESTING_REPORT.md). The sections below are the older running record.

> **Master pass (17 Nov 2026, evening):** UI redesign, RAG audit (extractive, no LLM), accuracy audit (nothing in the models changed), output-neutral retrieval speed-up. Start with [`docs/V7_FINAL_COMPLETION_REPORT.md`](docs/V7_FINAL_COMPLETION_REPORT.md) (section "MASTER PASS") and [`docs/V7_FINAL_TEST_RESULTS.md`](docs/V7_FINAL_TEST_RESULTS.md): pytest 489, Vitest 118, browser 179/179, smoke 55/55.


_Living record. Last updated: 2026-11-16 (final autonomous completion run, §16)._
Everything below is either **verified** (I ran/inspected it this session) or explicitly marked **pending / not done**.
No metric in this file is estimated: results appear only after a real run, with the command that produced them.

## 1. Hardware / environment (verified)

| Item | Value |
|---|---|
| GPU | GTX 1650, 4 GB (≈2.3 GiB usable by PyTorch after the CUDA context / Windows) |
| CPU / RAM | i5-10300H (4 cores / 8 threads), 7.9 GB |
| ML environment | `.venv-plantify` — Python 3.11.4, torch 2.6.0+cu118 (CUDA works), torchvision 0.21.0, transformers 4.44.2, scikit-learn, matplotlib |
| Backend deps added to `.venv-plantify` | `flask==3.0.3`, `flask-cors`, `pytest` (additive pip install, nothing removed or upgraded) |
| `.venv` | CPU-only torch, Flask 3.0.3 (the legacy app's env) — untouched |
| `.venv-1` | broken launcher (`uv trampoline failed`) — untouched, not used |
| Node | v22.23.2 / npm 10.9.8 |

### Measured on this GPU (scratchpad benchmarks, synthetic batches)
**fp16 mixed precision is much SLOWER than fp32 on the GTX 1650** (it has no tensor cores):

| Model | fp32 | fp16 autocast |
|---|---|---|
| ViT-B/16, bs 8 | 14.2 img/s | 2.8 img/s |
| Custom CNN (128 px), bs 64 | 414.6 img/s | 94.1 img/s |
| MobileNetV2 (224 px) fp32 | ≈180 img/s (bs 16–24) | (172 img/s at bs 32, 2.2 GiB) |

→ Decision: AMP is **off by default** in all training scripts (`--amp` opts in). This is also why the earlier ViT smoke test in `ml/vit/runs/smoke/` ran at only 2.4 img/s (it used fp16).
ViT-B/16 fp32 needs batch size 4 (× grad-accum 8) to fit; batch 8 ran out of memory.

## 2. Phase 1 — Audit and backup — DONE
* Audit report was delivered earlier in the session (see conversation); key facts:
  `backend/`, `frontend-react/`, `tests/` were **empty**; MobileNetV2 / CNN / chatbot-RNN had **no implementation**; the only live app is `legacy_flask_app/`.
* SHA-256 (first 16 hex): `legacy_flask_app/models/trained_model/model.safetensors` = `legacy_flask_app/trained_model/model.safetensors` = `A19F4242C389883C` (**identical duplicates**); `models/existing_model_backup/model.safetensors` = `39D14CA9CF7840CA` (different, an older model); `ml/vit/vit_explainability.py` = `legacy_flask_app/vit_explainability.py` = `140903D2D4B4D8AA`.
* **Backup**: `backups/pre_mission_2026-11-14/` (339 MB, 54 files, `HASHES.sha256.txt` lists SHA-256 of every file): `users.db`, `knowledge_base/`, `disease_description.json`, the served ViT checkpoint dir, `ml/data/manifest.csv`, `class_mapping.json`, `ml/reports/`, and the key legacy `.py` files. The 64k-image dataset was **not** copied (it is read-only for every script here).
* Nothing existing has been deleted, renamed or overwritten. Existing files edited so far (additive only): `ml/vit/train_vit.py` (AMP opt-in flag, `--max-minutes`, worker thread cap).

## 3. Phase 2 — Dataset validation — DONE (existing split is valid, kept)
Run this session (commands in `docs/DATASETS.md`):
* `ml/data/audit_dataset.py` (new): 64,199 manifest images — **0 missing, 0 unreadable** (full decode), all 256×256; 5 files on disk are not in the manifest (documented exclusions, see `docs/DATASETS.md`); **18 exact byte-duplicate groups, all inside a single split** (0 across splits, 0 across classes). Imbalance 3.49× (max/min per class).
* `ml/data/validate_split.py --hash-audit` re-run → report `ml/reports/split_validation_rerun_2026-11-14.json`: **ALL CHECKS PASSED** (no source-photo / group / near-duplicate leakage across train/val/test; class mapping consistent with folders and manifest).
* Split: train 44,907 / val 9,647 / test 9,645 (69.9 / 15.0 / 15.0 %). Manifest left unchanged.

## 3b. Phase checklist (updated 2026-11-14 14:35)

| # | Phase | Status |
|---|---|---|
| 1 | Audit + backup | **done** (52/52 preserved files re-verified byte-identical to the backup after all edits) |
| 2 | Dataset validation | **done** — existing split valid and kept |
| 3 | ViT pipeline | **done** — fine-tuned 3/3 epochs, test-evaluated (99.78 % accuracy) |
| 4 | MobileNetV2 | **done** — 8/8 epochs, test-evaluated (99.73 %) |
| 5 | Custom CNN | **done** — 20/20 epochs, test-evaluated (99.62 %) |
| 6 | Model comparison | **done** — `ml/reports/model_comparison.json`, charts, `docs/RESULTS.md`; experiment audit 50/50 pass |
| 7 | Agricultural assistant | **done** (grounded TF-IDF retrieval + GRU intent supplement); RNN trained on SYNTHETIC data, **not KCC** (no KCC data available) |
| 8 | Flask backend | **done** — required endpoints + extras, verified with real checkpoints through the Vite proxy |
| 9 | React frontend | **done** — 7 pages, build OK, 17 Vitest tests pass, real-browser run 59/59 |
| 10 | Testing | **done** — pytest 116 passed, Vitest 17 passed, build OK, experiment audit 50/50, real-browser (headless Edge) 59/59 (`docs/TESTING_REPORT.md`) |
| 11 | Documentation | README, ARCHITECTURE, DATASETS, MODEL_TRAINING, API_DOCUMENTATION, KNOWN_ISSUES, SECURITY_REVIEW, DEMO_GUIDE **written**; `RESULTS.md` auto-generated from real reports; `TESTING_REPORT.md` from the final runs |

## 4. Phases 3–6 — Models and comparison (see section 8 for live run status)
Status table is updated as runs finish. **No result is listed until it was produced by `ml/evaluation/evaluate_model.py` on the test split.**

| Model | Code | Training run | Test evaluation |
|---|---|---|---|
| ViT-B/16 (`google/vit-base-patch16-224`, fine-tuned) | `ml/vit/*` (existing, extended) | `ml/vit/runs/vit_b16_v1` (3 epochs) | 99.78 % (see §9) |
| MobileNetV2 (torchvision ImageNet weights, fine-tuned) | `ml/mobilenet/mobilenet_model.py`, `ml/common/train_classifier.py` | `ml/mobilenet/runs/mnv2_v1` (8 epochs) | 99.73 % (see §9) |
| Custom CNN (from scratch) | `ml/cnn/cnn_model.py`, `ml/common/train_classifier.py` | `ml/cnn/runs/cnn_v1` (20 epochs) | 99.62 % (see §9) |

Design deviation from `docs/ARCHITECTURE_CORRECTIONS.md`: MobileNetV2 and the CNN are implemented in **PyTorch** (one trainer, one evaluator, one checkpoint format `.pt`) instead of Keras `.keras` files. Reason: Keras 3 with the PyTorch backend would add a second training stack to debug on a 4 GB GPU for no benefit; the independence requirement (separate script/config/checkpoint/evaluation per model) is unaffected.

## 5. Legacy components (preserved, unchanged)
`legacy_flask_app/` (Flask app, Streamlit client, RAG, knowledge base, users.db, three ViT checkpoints), `MP_dataset/`, `ml/data/manifest.csv`, `ml/reports/*` originals.

## 6. Known issues found so far (current, complete list: `docs/KNOWN_ISSUES.md`)
1. Hard-coded fallback `SECRET_KEY = 'your_default_secret_key'` in `legacy_flask_app/config.py` (legacy app left as-is; the new backend refuses to start with a default key outside dev mode).
2. `legacy_flask_app/models/trained_model` (served) is a fine-tune of the third-party `Abhiram4/PlantDiseaseDetectorVit2`; its 99.8 % "val_accuracy" in `training_report.json` is not a measurement on this project's test split.
3. Three duplicate/near-duplicate 343 MB ViT checkpoints inside the legacy app (two byte-identical).
4. `ml/vit/vit_explainability.py` creates `static/generated/` relative to the current directory at import time.
5. `.venv-1` is broken (dangling uv launcher).

## 7. Development decisions
* Keep the existing prepared split; do not regenerate.
* PyTorch for all three classifiers; AMP off (measured).
* Backend does not duplicate the 343 MB checkpoints: `backend/model_registry.json` points at checkpoints inside `ml/**/runs/` (or `backend/model_weights/`).
* The legacy third-party ViT is exposed (if at all) only as a clearly-labelled *reference* model, never as "my" ViT.
* KCC / RNN chatbot: **not implemented** — no verified KCC data exists in the project (see `docs/KNOWN_ISSUES.md`).

## 8. Live run log
_(appended automatically as runs start/finish)_

* 2026-11-14 10:12 — ViT-B/16 full fine-tune started: `ml/vit/runs/vit_b16_v1`, 3 epochs, batch 4 × accum 8 (effective 32), fp32, 44,907 train / 9,647 val images, seed 42. Test split untouched.
* 2026-11-14 10:45 — **RNN (GRU) chatbot component added** (`ml/chatbot/`): CPU training finished (`ml/chatbot/runs/intent_gru_v1`). Trained on a SYNTHETIC template corpus because no KCC data exists on this machine (searched Desktop/Downloads/Documents: only unrelated mental-health/finance files, not touched). Held-out-template test: GRU 37.0 % accuracy vs keyword rules 68.5 % — the GRU is therefore only a supplement that fills keyword-rule misses (final audit: it changes 0 of 378 predictions, and it does not reject out-of-scope questions). pytest now 96 passed.
* 2026-11-14 10:50 — ViT epoch 1 at batch 8500 / 11226, running; `ml/run_pipeline_after_vit.sh` waiting.
* 2026-11-14 12:51 — ViT fine-tune finished (3/3 epochs, 9,519 s, best val acc 99.63 %). The post-ViT watcher had been stuck (its process check matched itself); fixed and restarted. A duplicate pipeline copy ran ~20 s concurrently and was stopped; no training affected.
* 2026-11-14 12:52–13:02 — test evaluations: ViT-B/16 (this project) accuracy 99.78 %, macro F1 99.79 %; legacy third-party ViT (reference only) 99.94 %.
* 2026-11-14 13:02–13:41 — MobileNetV2 8/8 epochs (39.1 min), test accuracy 99.73 %, macro F1 99.72 %.
* 2026-11-14 13:42–14:25 — Custom CNN 20/20 epochs (41.9 min), test accuracy 99.62 %, macro F1 99.61 %.
* 2026-11-14 14:25 — comparison built. 14:26 — `audit_results`: ALL 39 CHECKS PASSED. Final pytest 96 passed, Vitest 13 passed, `npm run build` OK. End-to-end check through the Vite proxy with all four real checkpoints OK.

## 9. Final results summary (all measured on the same 9,645-image held-out test split)

| Model | Accuracy | Macro F1 | Errors | Size | CPU ms / GPU ms (batch 1) |
|---|---|---|---|---|---|
| ViT-B/16 (fine-tuned here) | 99.78 % | 99.79 % | 21 | 327 MB | 440.5 / 29.2 |
| MobileNetV2 (fine-tuned here) | 99.73 % | 99.72 % | 26 | 8.9 MB | 30.6 / 8.7 |
| Custom CNN (from scratch) | 99.62 % | 99.61 % | 37 | 9.2 MB | 24.1 / 2.3 |
| *legacy third-party ViT (reference, not mine)* | 99.94 % | 99.93 % | 6 | 327 MB | 425.5 / 28.9 |

Caveats: the three models are within about 0.2 percentage points; ViT vs MobileNetV2 differ by 5 test images, which I would not call a meaningful difference.
MobileNetV2 and the CNN reached their best validation accuracy at their *last* epoch, i.e. they had not clearly converged; longer training might change the ranking.
The legacy checkpoint scores higher, but its training data and any overlap with this test split are unknown, so that number is not comparable evidence of a better method.
PlantVillage is a controlled-background dataset; these numbers say nothing about field photographs.

## 10. Final QA and demonstration-readiness pass (2026-11-14, evening)

No model was retrained and no checkpoint, user database or backup was modified (SHA-256 of all four evaluated checkpoints re-verified; `legacy_flask_app/instance/users.db`, `knowledge_base/`, `manifest.csv`, `class_mapping.json` byte-identical to `backups/pre_mission_2026-11-14/`).

**Verified this pass (real outputs):** `audit_results` 50/50 (identical 9,645-image test set for all models, metrics recomputed from `predictions.csv`, class order read from inside each checkpoint equals `class_mapping.json`, SHA-256 match, legacy ViT labelled REFERENCE ONLY); pytest 116 passed; Vitest 17 passed; `npm run build` OK; headless-Edge end-to-end run against the real backend and checkpoints 59/59 (first run 53/59).

**Defects found and fixed:** ViT attention heat-map crashed on GPU (device mismatch, 1-line fix in `ml/vit/vit_explainability.py`; unmodified original remains in `legacy_flask_app/`); Compare page overflowed on phones/tablets; missing PlantVillage-only caveat and reference-model notices; History showed raw model keys; chatbot answered undocumented topics with a different disease/crop (now falls back) and could not list coverage; `weights_only=False` at inference, pixel-budget warning-only, raw filename stored, no security headers. Details: `docs/TESTING_REPORT.md` §4.

**Chatbot:** keyword rules 68.52 %, GRU alone 37.04 %, deployed hybrid 68.52 % on 378 synthetic held-out questions — adding the GRU changes 0 predictions, so it is not claimed to help. Retrieval stays the answer mechanism; KCC data was never available or invented.

**Not done / not claimed:** field-photo validation, other browsers or real devices, accessibility audit, authentication, deployment (nothing was deployed or exposed), multi-seed runs. Open security items: no authentication/rate limiting; legacy app has `debug=True` and a hard-coded key; two moderate react-router 6 advisories judged unreachable (`docs/SECURITY_REVIEW.md`).

**Release readiness:** ready for a *local* demonstration and academic viva (`docs/DEMO_GUIDE.md`); not ready for public deployment.

## 11. Reviewer-feedback implementation (2026-11-14, night)

No model was retrained; no checkpoint, database, knowledge base or backup was modified (52 preserved files re-verified byte-identical to `backups/pre_mission_2026-11-14/`; experiment audit still 50/50). Only existing file edited outside new files: `ml/vit/vit_explainability.py` (one line, earlier) plus additive helpers in `ml/common/labels.py`, `ml/common/checkpoint.py`.

| # | Reviewer requirement | Status | Main files | Test evidence (executed) |
|---|---|---|---|---|
| 1 | Healthy-vs-diseased comparison with verified healthy reference, side by side, KB-based differences, reference clearly labelled | **done** (12 crops; Orange/Squash: stated unavailable) | `backend/services/comparison_service.py`, `backend/routes/reference_routes.py`, `backend/reference_images/`, `ml/evaluation/build_healthy_references.py`, `components/ResultPanels.jsx` | pytest (selection rule recomputed, integrity, endpoint, per-class status), Vitest (4), browser (healthy + diseased + Orange) |
| 2 | Live camera capture (permission, preview, capture, retake, upload alternative, API, errors, release) | **done**; real webcam/phone not tested | `components/CameraCapture.jsx`, `pages/Detect.jsx`, route `/capture` | Vitest (10 camera tests, mutation-checked, + 5 capture/upload/tab tests), browser with Chromium fake camera (denied, unsupported, capture, retake, release, prediction) |
| 3 | Highlight influential regions: ViT attention rollout (reuse), overlay, side by side, opacity control, honest limits | **done, with limits** (not a segmentation; no infected %; Grad-CAM added for MobileNetV2/CNN) | `backend/services/explainability_service.py`, `ml/vit/vit_explainability.py` (reused), `components/ResultPanels.jsx` | pytest (rollout/Grad-CAM grids, Grad-CAM correctness on a known toy model, identical image sizes), Vitest (5), browser (4 models, equal natural sizes, slider) |
| 4 | Structured, source-labelled treatment guidance; missing info stated; no dosages | **done** (KB has no recovery timeline → Warning Signs, labelled) | `backend/services/recommendation_service.py`, `components/ResultPanels.jsx` | pytest (nine parts, verbatim-from-source for all 36 classes, missing-treatment, no dosage numbers, RAG sources), Vitest (4), browser |
| 5 | "Prediction confidence: XX%" + required explanation; no severity wording | **done** | `backend/services/prediction_service.py`, `components/ResultPanels.jsx`, History/About/Home wording | pytest (3 models), Vitest (2), browser |
| 6 | ViT / MobileNetV2 / CNN all still work; method per model; no fake heat-maps | **done** | registry `explanation_method`, explainability service | pytest (3 fixtures + 9 real-checkpoint cases), browser (4 models) |
| 7 | Tests | **done** — pytest 170 passed, Vitest 47 passed, browser 59/59 + 58/58, `npm run build` OK | `tests/test_reviewer_features.py`, `src/test/features.test.jsx`, `qa/browser_qa_features.mjs` | `docs/TESTING_REPORT.md` §6 |
| 8 | Documentation | **done** | README, PROJECT_STATUS, ARCHITECTURE (§5b), API_DOCUMENTATION, TESTING_REPORT (§6), KNOWN_ISSUES (#23–29), DEMO_GUIDE | – |

**Remaining limitations:** heat-maps are visual aids only and were not evaluated for faithfulness; no exact infected-area measurement is possible without a validated segmentation model and pixel-level annotations; healthy references are dataset examples, not field photographs; guidance text is project-authored (no literature citations);
camera tested with Chromium's fake device only; PlantVillage-only evaluation; no authentication; not deployed.

## 12. Image validation and OOD handling (2026-11-14, night)

No classifier was retrained; no checkpoint, knowledge base, database or backup was modified. Existing prediction, explanation, comparison and guidance features are unchanged for accepted images.

| # | Requirement | Status | Main files | Evidence (executed) |
|---|---|---|---|---|
| 1 | Image validation service: readability, resolution/quality, plant presence, supported-domain check; pretrained detector with provenance | **done** — readability (existing), quality (`ml/ood/quality.py`), plant presence (zero-shot OpenAI CLIP ViT-B/32, unmodified, revision + SHA-256 recorded), domain (classifier-embedding detectors) | `backend/services/validation_service.py`, `ml/ood/{quality,plant_presence,decision}.py` | pytest 55 (`tests/test_validation.py`), browser 18/18 |
| 2 | OOD method investigated and evaluated, no arbitrary thresholds | **done** — softmax, max-logit, energy, Mahalanobis, class-prototype cosine compared per model on a dev half; temperature-scaled calibration; thresholds by stated rules; quality thresholds from degradation experiments | `ml/ood/{extract_features,extract_clip,evaluate_ood,quality_study,evaluate_pipeline}.py`, `backend/validation_artifacts/` | `docs/VALIDATION_RESULTS.md` (generated from `ml/reports/ood/*.json`) |
| 3 | RAG integration | **done** — rejected/uncertain images get retrieved guidance (supported crops from the knowledge base, capture guidance, candidate comparison from verbatim KB text), accepted ones keep the structured, cited guidance; the assistant answers photo/rejection questions from a cited guidance document | `backend/services/guidance_service.py`, `backend/guidance/image_capture.md`, `chatbot_service.py` | pytest, Vitest, browser |
| 4 | Eight explicit response states, distinguished in the UI, no diagnosis when validation fails | **done** | `ml/ood/decision.py`, `prediction_service.py`, `components/ValidationPanels.jsx`, `pages/Results.jsx` | pytest (each state forced, precedence, no leakage), Vitest 18, browser (distinct state pages) |
| 5 | Tests with false acceptance / rejection rates on a separate dataset | **done** (see limits) | `ml/ood/build_ood_collection.py` → 1,199 unrelated images (dev/test halves) + 236 PlantDoc field photos | below |
| 6 | Documentation | **done** | PROJECT_STATUS, ARCHITECTURE §5c, API_DOCUMENTATION, TESTING_REPORT §7, KNOWN_ISSUES #30–40, DATASETS §5, SECURITY_REVIEW, VALIDATION_RESULTS | – |

**Measured (test halves, `docs/VALIDATION_RESULTS.md`):**

| Model | false rejection of supported PlantVillage test leaves | false acceptance of 595 unrelated test photos | field photographs accepted (PlantDoc) |
|---|---|---|---|
| ViT-B/16 | 2.6 % | 0.3 % (2/595; both unfamiliar-crop leaves) | 8.9 % |
| MobileNetV2 | 3.1 % | 0.8 % (5/595; flowers) | 8.1 % |
| Custom CNN | 5.7 % | 0.7 % (4/595; flowers) | 7.2 % |

Blurred (σ ≥ 2) and low-resolution (≤ 48 px) supported leaves: ≥ 99.7 % flagged `LOW_QUALITY_IMAGE`, 0 % accepted. Tests run: pytest 225 passed, Vitest 65 passed, real-browser 59/59 + 58/58 + 18/18, experiment audit 50/50 unchanged.

**Honest limits.** Reliable OOD validation was achieved *on the collections tested* (flowers, cats/dogs, human faces, buildings, ground textures, four unfamiliar crops); it is **not** perfect detection of arbitrary images and many categories were not tested. Most genuine **field photographs of supported crops are declined** (7–9 % accepted) and the classifiers' accuracy on them is only 19–38 % (226 PlantDoc images, approximate class matching), so PlantVillage-only training remains the dominant limitation. `UNSUPPORTED_CROP` cannot be separated from "supported crop photographed differently". Calibration fixes in-distribution scores but does not transfer to different photographs. Disease severity is not measured. Dev/test halves share sources, so test false acceptance is probably optimistic. See `docs/KNOWN_ISSUES.md` #30–40.

**Three different things:** *classification confidence* (the model's score for its predicted class), *OOD detection* (does the image resemble the training photographs at all — a separate signal that high confidence never overrides) and *disease severity* (not measured).

## 13. Image-aware, evidence-grounded RAG analysis (2026-11-15)

Extension of the existing system (nothing rebuilt; checkpoints, datasets, databases, knowledge base and legacy app untouched).

| # | Requirement | Status | Where |
|---|---|---|---|
| 1 | Upload + live camera; plant / leaf / supported-crop / quality detection; real-world photographs | **done** (camera shares the uploader) | `AnalysisService`, `ml/field/analysis_core.py`, Detect/Camera mode switch |
| 2 | Three models integrated; predicted crop, disease, per-class scores, confidence, version, checkpoint hash | **done** | `analysis_service.py` |
| 3 | Image-aware RAG, local vector DB + local embeddings, no API key; retrieval depends on the image; never replaces the prediction | **done** | Qdrant (embedded) `backend/rag_store/`, CLIP + ViT image vectors, bge-small text, `ml/rag/` |
| 4 | Model comparison, evidence check, disagreement flagged, uncertain when evidence insufficient, no diagnosis for rejected | **done** | `decide_state`, `verification` block |
| 5 | Auditable feedback workflow for verified incorrect predictions | **done** (reviewer CLI, audit table, export manifest; no retraining) | `backend/services/feedback_service.py`, `ml/feedback/` |
| 6 | Independent external evaluation, dev/test separated, full metrics | **done — target NOT reached** | `ml/field/`, `docs/FIELD_EVALUATION.md` |
| 7 | Confirmed / uncertain result content; three accuracy notions distinguished | **done** | `Analysis.jsx`, `AnalysisPanels.jsx` |
| 8 | Frontend integration, responsive, navigation kept | **done** | `/analysis`, Detect/Camera, Models page |
| 9 | Tests | **done** | pytest 271, Vitest 83, browser QA 31/31 (+ earlier suites) |
| 10 | Documentation | **done** | ARCHITECTURE §5d, DATASETS §6, API_DOCUMENTATION, TESTING_REPORT §8, KNOWN_ISSUES #41–51, FIELD_EVALUATION, SECURITY_REVIEW |

**Measured (independent real-world photographs, 5,175 supported images, `docs/FIELD_EVALUATION.md`):** ViT-B/16 accuracy **36.7 %** (95 % CI 35.4–38.0 %), macro F1 31.5 %; 0.8 % confirmed (90.5 % correct within that subset); false rejection 56.1 %; false acceptance of unsupported field photographs 2/3,432 and of unrelated photographs 0/595.
Laboratory contrast (PlantVillage test): accuracy 99.78 %, 92.8 % confirmed, 99.98 % correct within the confirmed subset. **The ≥ 95 % external target was not reached and was not forced.**

## 14. Accuracy-first pass (2026-11-15): v3 models, locked test, HTTP-500 fix, RAG evaluation

Full factual account, per-phase reports and the complete list of unresolved issues: **`docs/ACCURACY_REPORT.md`** (details: `DATASET_QUALITY_REPORT.md`, `REALWORLD_MODEL_V3_RESULTS.md`, `RAG_EVALUATION.md`).

* **HTTP 500 fixed** (lazy-import race + GPU OOM with no recovery): `backend/utils/warmup.py`, inference lock + VRAM-bounded LRU in `model_registry.py`; 54/54 concurrent requests across 9 models OK.
* **Data:** 95,440 files audited; v3 partition (`ml/realworld/data_v3/partitions_v3.csv`) with leakage tests; PlantCity gray leaf spot held out as unverifiable; out-of-source probe: previous best ViT = **51.9 %** on three never-seen sources.
* **Models:** `vit_b16_rw_v3`, `mnv2_rw_v3`, `cnn_rw_v3` (new directories; every earlier checkpoint unchanged). Development set (not independent): ViT 76.5 % (v2: 78.2 %, v2+v3 vote 79.1 %). **Locked test (opened once, frozen 23:13:36): ViT v3 92.1 % (91.0–93.1) over the only 3 evaluable classes (all grape); Black rot 61 %; 33 classes not evaluable.** CONFIRMED coverage 16.7 % (dev) / 3.2 % (locked).
* **Default serving profile is now `v3`** (`backend/config.py` → `analysis_config_v3.json`); the original profile (`analysis_config.json`, unchanged) is selectable with `PLANTIFY_ANALYSIS_CONFIG`.
* **RAG:** unbiased held-out answer-correct 80 % (CI 55–93, n = 15); 5 retrieval defects fixed; 21/24 disease documents have an external source (`backend/kb_sources.json`).
* **The 91 % target is NOT demonstrated** as a general real-world accuracy; see the report.
* Tests: pytest 343 passed; Vitest 82/83 on the full run (1 timing flake, 18/18 in isolation); build OK.


## 15. Second pass (2026-11-16): unsupported-image gates, serving parity, RAG answerability, application QA

Full factual account (per-metric table: target / measured / dataset / independent / met): **`docs/ACCURACY_REPORT.md`** section S1–S6. Details: `docs/UNSUPPORTED_IMAGE_SAFETY.md` (new), `docs/REALWORLD_MODEL_V3_RESULTS.md` §5, `docs/DATASET_QUALITY_REPORT.md` and `docs/RAG_EVALUATION.md` (second-pass sections), `docs/FINAL_PROJECT_REPORT.md`, `docs/VIVA_QA.md`, `docs/Plantify_Final_Presentation.pptx`.

* **The ≥ 90 % real-world classification target is still not reached** (ViT v3 76.5 %, vote 79.1 % on the non-independent development set; macro-F1 0.75 / 0.77). The sealed set was not touched again.
* **Unsupported-image gates** (crop agreement via zero-shot CLIP; similarity to the predicted class's training embeddings) in **both** endpoints for ViT v3 and MobileNetV2 v3: false CONFIRMED on 962 unseen unsupported-crop photographs 2.2 % → 0.8 % (ViT v3); development CONFIRMED coverage 16.7 % → 13.6 % (accuracy among CONFIRMED 95.5 % → 97.4 %). τ unchanged. Assets: `backend/gate_assets_*.npz`; thresholds in `analysis_config_v3.json` / `validation_config.json` (backups `*.pre_gates.json`).
* **Fixed:** MobileNetV2 v3 / CNN v3 served on a different view than their policies (parity now exact, 60/60 real requests); EXIF orientation applied (`backend/utils/image_utils.py`); cited KB passages shown for confirmed v3 results (`CitedEvidencePanel`); chatbot multi-intent, disease-name masking, conservative spelling repair, answerability check (missing-information 0/12 → 8/12 on a fresh set).
* **Data findings:** 12 of 12 new feature files validated; independent unsupported-crop set (`ml/realworld/data_v4/`, 2,072 images, 19 crops); ≈ 1 % non-leaf stock images / figures in the data (listed, not deleted); label noise bounded at ≈ 2.7 % of the development set.
* **Source verification:** 27 external pages read in full (verbatim quotes) covering 23 of 24 diseases; 5 KB claims disagree with a source (recorded in `backend/kb_sources.json`, KB text unchanged); tomato early blight unreadable.
* **Tests:** see `docs/ACCURACY_REPORT.md` S6. Browser QA: original 59/59; v1-profile analysis 31/31; **v3 analysis 31/31** (`frontend-react/qa/browser_qa_analysis_v3.mjs`, results `docs/browser_qa_analysis_v3_results.json`). Stress: 66/66 HTTP 200 (`ml/realworld/v4/stress_test.py`).
* **Not done:** no retraining (unjustified and unmeasurable without a new sealed set); no physical phone / webcam test; the Vitest flake was not reproduced.

### How to launch the final application

```
# 1. backend (http://127.0.0.1:5000): double-click start_backend.bat, or
.venv-plantify\Scripts\python.exe -m backend.app
# 2. frontend (http://localhost:5173): double-click start_frontend.bat, or
cd frontend-react && npm run dev
# optional: the original (v1) analysis profile instead of the v3 default
set PLANTIFY_ANALYSIS_CONFIG=backend/analysis_config_v1.json
# tests
.venv-plantify\Scripts\python.exe -m pytest -q          # backend + ML (real checkpoints)
cd frontend-react && npx vitest run                     # frontend (85 tests)
node frontend-react/qa/browser_qa_analysis_v3.mjs <out-dir> <repo-root> ml/reports/realworld_v4/qa_images.json   # real-browser QA (backend + npm run dev running)
```

## 16. Final autonomous completion run (2026-11-16, evening)

Details: `docs/FINAL_RUN_EXPERIMENTS.md`, `docs/ACCURACY_REPORT.md` (top section), `docs/RAG_EVALUATION.md` §11, `docs/KB_DISAGREEMENT_INVESTIGATION.md`, `docs/TESTING_REPORT.md` §9, `docs/MANUAL_HARDWARE_TEST_CHECKLIST.md`.

| Item | Status |
|---|---|
| Preservation (checkpoint / frozen-file / Qdrant / KB hashes) | **done** — `ml/reports/final_run/preserved_before_final_run.json` (2,267 files); only the two configs changed on purpose (`model_registry.json`, `analysis_config_v3.json`; backups `*.pre_two_model.json`); `ml/realworld/sets.py` hash unchanged (`f4356fe3…`) |
| Two-model main workflow (ViT-B/16 primary, MobileNetV2 secondary; CNN archived, not deleted) | **done and verified** (pytest, Vitest, 4 browser suites) |
| One-command launcher `start_plantify.bat` / `stop_plantify.bat` | **done and verified** (fresh start, reuse, port conflict, stop, proxy check) |
| Controlled accuracy experiments | **done: 6 MobileNetV2 + 2 ViT runs; no improvement demonstrated; ≥ 90 % NOT reached** (best development 76.4–78.3 %, ViT) |
| New independent evaluation data | **blocked by an external dependency** — no unseen source exists locally; structure + validator ready (`ml/realworld/expert_collection/`), no data invented |
| RAG per model | **done and verified** (216/216 each); 1 defect found and fixed; the five KB disagreements re-investigated, KB unchanged |
| Hardware tests (webcam / phone) | **pending** — checklist written |
| Docs / presentation | updated (`Plantify_Final_Presentation.pptx`; the previous deck is kept as `…pre_final_run.pptx`; slide fit checked, not rendered) |
| KCC / RNN | **not done** — no KCC data; the RNN stays synthetic-trained |
| Authentication / deployment | out of scope; not done |

Final counts: pytest 381, Vitest 86, browser 166 checks (31 + 59 + 58 + 18). Start: **double-click `start_plantify.bat`**.

## 17. V6 improvement run (2026-11-16, night)

Full account: `docs/V6_IMPROVEMENT_REPORT.md`. **The >= 90 % real-world target is NOT reached** (development ViT 76.4 % -> 78.2 % with the validated fusion; not independent evidence).

| Item | Status |
|---|---|
| Gap diagnosis, post-hoc experiments (class prior, CLIP crop prior, fusion, kNN, per-crop temperature), seed variance | **done** (`ml/reports/v6/`) |
| Validated ViT + MobileNetV2 fusion served in `/api/disease/analyze` (accuracy 76.4 -> 78.2 %, coverage 14.1 -> 15.1 %, accuracy among CONFIRMED 97.2 -> 98.3 %, false CONFIRMED on unsupported crops 1.04 -> 0.83 %) | **done and verified** (`tests/test_v6_fusion.py`, browser QA) |
| No new checkpoint adopted (ViT / MobileNetV2 training variants and seeds showed no gain on both development sets) | **done** |
| Image-quality advice (`/api/image/quality`, `quality_advice`): only 2 of 14 signals validated; lighting / glare / clutter never block | **done and verified** |
| RAG: unsupported-topic refusal (keyword + semantic), provenance, conflict notes, follow-ups; proposed KB corrections recorded separately | **done and verified**; paraphrase handling still weak (~60 %) |
| UI: pre-flight photo check, staged progress, fusion summary, one map per model, follow-ups / conflicts | **done and verified** (Vitest 93, browser 169 checks) |
| pytest 412 passed; concurrency 36/36 x 200; repeated inference deterministic | **done** |
| Physical webcam / phone, agronomist review, expert-labelled data, KCC, authentication | **not done / blocked** |

## V7 premium transformation (2026-11-17, night)
Accounts with **username / email + password** sign-in (Argon2id; the one-time-code, e-mail and SMS authentication of the earlier release was removed on 2026-11-18), profiles, personal dashboard, history, assistant conversations, activity log, administration, database migrations, premium UI with dark theme, and the single-matrix confusion explorer. ML models, thresholds, fusion, tiers and evaluation data unchanged (1 150 artefact hashes verified). There is no e-mail delivery, so nothing about delivery needs verifying; **forgotten passwords are reset by the administrator** (`python -m backend.auth.cli set-password`). Reports: `docs/V7_CREDENTIAL_AUTHENTICATION.md, docs/V7_{PREMIUM_UI,AUTHENTICATION,DATABASE_ARCHITECTURE,SECURITY,USER_ACTIVITY,GRAPH_REDESIGN,FINAL_INTEGRATION}_REPORT.md`. Backup of the previous state: `backups/pre_v7_premium/`.
