# V7 final test results (master pass, 2026-11-17 evening)

*Every line below is a command that was actually run in this pass, with its exact result. Logs: `ml/reports/v7/master/logs/` and `ml/reports/v7/master/qa/`. Baseline before this pass (V7 final run): pytest 448, Vitest 108, browser 179, smoke 55/55.*

## 1. Summary

| Suite | Command | Result |
|---|---|---|
| **pytest** (whole project, incl. ML pipeline, backend integration, RAG, validation) | `.venv-plantify/Scripts/python.exe -m pytest tests -q` | **489 passed**, 0 failed, 7 warnings (third-party FutureWarnings), 397.6 s |
| of which new in this pass | `tests/test_v7_master_rag.py` 37, `tests/test_v7_master_perf.py` 4 | 41 passed (448 + 41 = 489) |
| **Vitest** | `npx vitest run` (in `frontend-react`) | **118 passed** in 8 files (108 baseline + 10 new in `master.test.jsx`); 0 failed |
| **Production build** | `npm run build` | OK (264 kB JS, 26 kB CSS, 392 kB lazy charts chunk) |
| **Browser — V7 analysis suite** (real backend, real models) | `node qa/browser_qa_analysis_v7.mjs …` | **44 / 44** (first run 41 / 44, see §3) |
| **Browser — validation suite** | `QA_MODEL=vit node qa/browser_qa_validation.mjs …` | **18 / 18** |
| **Browser — reviewer features** (camera permission flows with a fake camera, comparison, feedback) | `node qa/browser_qa_features.mjs …` | **58 / 58** |
| **Browser — original app suite** | `node qa/browser_qa.mjs …` | **59 / 59** |
| Browser total | | **179 / 179** (same count as the V7 final run) |
| **API smoke** (health, both models, class alignment, every tier, chatbot, history, feedback, evaluation endpoints; no HTTP 5xx) | `python -m ml.reports.v7.final_smoke` | **55 / 55** |
| **Responsive + accessibility sweep** | `qa/master_screens.mjs`, 6 widths | **54 page audits: 0 overflow, 0 broken images, 0 console / HTTP errors, 1 `h1` each** |
| **Contrast** | `ml/reports/v7/master/contrast_check.mjs` | 18 / 18 pairs ≥ 4.5:1 |
| **Metric re-computation** | `ml/reports/v7/master/verify_accuracy.py` | 80.25 % / 76.45 % / 70.88 % reproduced from the confusion matrices |
| **Launcher** | `plantify_launcher.ps1 start -Detach -NoBrowser` / `stop` | started several times (start-up timed twice: 17.9 s and 18.1 s), stopped cleanly each time; path browser → Vite → Flask verified by the launcher |

## 2. Runtime verification of the 20 functional points (Phase 7)

| # | Point | How verified | Result |
|---|---|---|---|
| 1 | Application starts | launcher | pass (≈ 18 s) |
| 2 | Frontend ↔ backend | launcher proxy check; dashboard reads 5 endpoints | pass |
| 3 | Upload | browser suites + sweep (real file chosen through the DevTools protocol) | pass |
| 4 | Image validation | validation suite 18/18; wrong-type file rejected in the browser (Vitest + browser) | pass |
| 5 | Prediction endpoint | smoke + browser | pass |
| 6–7 | ViT-B/16 and MobileNetV2 inference | smoke (both models, 36-class alignment); live probe shows both models' raw and calibrated scores | pass |
| 8 | Fusion as implemented | `tests/test_v6_fusion.py`, `test_v7_crop_views.py`; live: fused confidence = decision value, probes identical before/after the optimisation | pass |
| 9 | Confidence status | `test_v7_tiers.py`; live tiers for 5 photographs: Confirmed, Confirmed, Probable, Uncertain, Unsupported | pass |
| 10 | Explainability | browser (maps drawn for both models); smoke | pass |
| 11–12 | Disease info; treatment / prevention | browser (confirmed result shows symptoms, causes, treatment, prevention with sources) | pass |
| 13 | RAG retrieval | live probe: 8 passages with document › section; 37 RAG tests | pass for what exists (extractive; no LLM) |
| 14–15 | Chatbot; citations genuine | live probe (10 questions), tests: every cited section exists and every answer line is verbatim text of it | pass |
| 16–17 | History saves / loads | smoke; Vitest; the sweep's own analyses were saved and deleted by client id | pass |
| 18 | Error handling | Vitest (backend down, invalid file, retry); browser suites; HTTP 400/413/503 handlers | pass |
| 19 | Mobile interface | **automated emulation only** (375, 390, 768 px) | pass in emulation; **no physical phone tested** |
| 20 | API contracts | no endpoint removed or changed; two read-only endpoints added; smoke 55/55; `held_out_test_accuracy` key kept | pass |

## 3. Failures found and what was done

| Where | Failure | Cause | Resolution |
|---|---|---|---|
| Vitest (first run after the redesign) | 6 failed | 4 asserted copy that Phase 6 required to change (held-out label, "Prediction confidence" heading of the notions panel, numbers printed inside the fusion banner / tier card), 2 were Compare-page assertions affected by reworded text and by one panel that crashed on a mismatched mock | assertions updated to the new wording **at equal or greater strength** (listed in §4); the crash was a real robustness bug (`ExternalEvaluation` assumed a field) and was fixed in the component |
| Browser V7 suite (first run) | 3 of 44 failed | the same deliberate changes: "Prediction confidence" → "Fused confidence"; checkpoint hashes moved into a disclosure; tier-card sentence replaced by the meter | assertions updated in `qa/browser_qa_analysis_v7.mjs` (§4), re-run: **44 / 44** |
| Responsive sweep (first run) | 20 distinct touch targets under 40 px | summaries, small links, slider | CSS fix, sweep re-run on the final CSS |
| Responsive sweep (first attempt) | killed at the time limit | machine had ≈ 0.3 GB free RAM; the sweep was split into one browser session per width | all widths completed |

No test was deleted or skipped, and no assertion was weakened to pass.

## 4. Assertions changed in existing tests (complete list)

| File | Old | New | Reason |
|---|---|---|---|
| `analysis.test.jsx` | column "Held-out test accuracy" | column "Evaluation-set accuracy" + "Raw score" + "Calibrated score" (role-specific), and a new test asserts the development-set header | Phase 6.3 |
| `analysis.test.jsx` | "2 · Prediction confidence" | "2 · Confidence for this photograph" | Phase 6.2 |
| `v6.test.jsx` | fusion box contains 81.0 % and 95.1 % | box says "not either model's own score", names the fused class, and **does not** repeat 81.0 % | value now printed once (meter) |
| `v6.test.jsx` | `tbody tr` count of the whole document = 2 | rows of the model table = 2 | checkpoint table added in a disclosure |
| `v7.test.jsx` | tier card contains "71.0 %", "95.1 %", "needed for probable: 50.0 %" | meter has `aria-valuenow` 71 and an accessible name with confirmed 95.1 % and probable 50.0 %; value printed only when asked; card without the flag does not repeat it | meter |
| `browser_qa_analysis_v7.mjs` | "Prediction confidence: n" | "Fused confidence: n" and not "primary model's score" | Phase 6.2 |
| `browser_qa_analysis_v7.mjs` | model rows = 2 anywhere; hashes visible | first table has 2 rows; 2 hashes in the details block match the pattern | disclosure |
| `browser_qa_analysis_v7.mjs` | tier-card text "Fused confidence of the two models" | meter present, name says confirmed from 94.8 %, value > 94.8 % | meter |

## 5. Not run, and why

| Item | Reason |
|---|---|
| Physical phone, tablet or projector test | no device available; human-only |
| Real webcam / camera capture | the machine has no camera exposed to the test browser; the suites use a fake-camera stream and permission-denied flows |
| Screen-reader, 200 % zoom, high-contrast checks | not automated here |
| Independent real-world accuracy test | no independent set exists |
| LLM failure / timeout tests | there is no LLM |
| Clean A/B of the speed-up | not run; see `V7_REALTIME_PERFORMANCE_REPORT.md` § 4 |

## 6. Preservation (hash check against `backups/pre_v7_master/HASHES.sha256.txt`)

* 174 files hashed before any change: **148 identical, 26 differ**. The 26 are all intentional: 3 backend files (`analysis_routes.py`, `model_routes.py`, `analysis_service.py`), 15 frontend source files (incl. the stylesheet), 3 frontend test files, 1 QA script, 3 docs, and `backend/instance/history.db`. `ml/rag/text_embedder.py` was also edited (added a method; not in the manifest).
* **Unchanged (verified):** ViT-B/16 v3 checkpoint `model.safetensors`, MobileNetV2 v3 `best.pt`, `backend/analysis_config_v3.json`, `backend/model_registry.json`, `backend/app.py`, `ml/data/class_mapping.json`, the knowledge base, `backend/rag_store/`.
* `history.db` differs only at the byte level: its 249 rows are identical to the baseline (row-content hash `e826077199e9` for both); the test runs' rows were deleted by client id or restored from the backup. `feedback.db` is byte-identical to the baseline.
* Backups: `backups/pre_v7_master/` (source, tests, docs, DBs, hash list).

## 7. Files modified or added in this pass

**Backend** — modified: `backend/routes/model_routes.py` (+`/api/coverage`), `backend/routes/analysis_routes.py` (+`/api/model/current-evaluation`), `backend/services/analysis_service.py` (batched/cached evidence retrieval; one wording fix), `ml/rag/text_embedder.py` (+`embed_queries`).
**Frontend** — modified: `App.jsx`, `api/client.js`, `components/{AnalysisPanels,Footer,Navbar,QualityPanel,ResultPanels}.jsx`, `pages/{About,Analysis,Assistant,Compare,Detect,History,Home}.jsx`, `styles/app.css`; tests `analysis/v6/v7.test.jsx`; QA `browser_qa_analysis_v7.mjs`.
**Added** — `frontend-react/src/test/master.test.jsx`, `frontend-react/qa/master_screens.mjs`, `tests/test_v7_master_rag.py`, `tests/test_v7_master_perf.py`, `ml/reports/v7/master/*` (probes, verification, contrast, sweep and QA logs), `docs/v7_master_ui/` (82 screenshots + sweep data), docs: `V7_UI_UX_REDESIGN_REPORT`, `V7_RAG_IMPLEMENTATION_AUDIT`, `V7_RAG_ENHANCEMENT_REPORT`, `V7_PREDICTION_ACCURACY_AUDIT`, `V7_MODEL_IMPROVEMENT_REPORT`, `V7_REALTIME_PERFORMANCE_REPORT`, `V7_INFORMATION_ARCHITECTURE_REPORT`, this file; appended sections to `V7_FINAL_DEMO_SCRIPT`, `V7_VIVA_NOTES`, `V7_KNOWN_LIMITATIONS`, `V7_FINAL_CHECKLIST`, `V7_FINAL_COMPLETION_REPORT`.
