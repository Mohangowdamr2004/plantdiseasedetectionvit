# Plantify V7 — final completion report (17 November 2026)

*Written for the project owner and the examiners. Status words are literal: **EXECUTED** = I ran it in this pass and the output is quoted or stored; **NOT DONE** = needs a person, a phone or a webcam. Raw evidence: `ml/reports/v7/final_completion_pass2/` (this pass: logs, result JSON, the 20 rendered slides, smoke output) and `ml/reports/v7/final_completion/` (logs of the earlier part of the same completion pass). Development figures are **not** independent real-world accuracy; the ≥ 90 % target is **not reached** and is not claimed.*

## 1. Scope kept
No model was retrained or touched; no fusion weight or confirmation threshold changed (`backend/analysis_config_v3.json` last modified 17 Nov 00:33, during the V7 run, not in this pass); the 14-crop / 36-class scope is unchanged; no feature or dependency was added. Protected-file verification (`python -m ml.reports.v7.snapshot_hashes verify`, executed at the end): **2,274 recorded, 1 changed** — `backend/analysis_config_v3.json`, the deliberate V7 change; the other 2,273 (checkpoints, knowledge base, Qdrant store, class mapping, sealed-set records) are byte-identical.

## 2. Files changed in this pass
| File | Change |
|---|---|
| `docs/Plantify_Final_Presentation.pptx` | regenerated from `docs/build_presentation_v7.js` (20 slides, notes on every slide); see §3 |
| `docs/build_presentation_v7.js` | the same polish edits (builder and deck stay in step; build command in §3) |
| `docs/V7_FINAL_DEMO_SCRIPT.md` | measured warm-up time 11–16 s; warning about the 92.1 % sealed grape-only figure printed on the result page; double-start behaviour |
| `docs/V7_VIVA_NOTES.md` | "+0.4" → "+0.3 (one photograph of 289)"; false-confirmation figure for unsupported crops "0.8 %" → "0.62 % of 962" |
| `docs/V7_FINAL_CHECKLIST.md` | extra reconciled numbers, backup folders |
| `docs/V7_KNOWN_LIMITATIONS.md` | "+0.4" → "+0.3"; Apple healthy → Cherry healthy "63" → "59 with the served fusion (63 with the V6 views)" |
| `docs/V7_ACCURACY_REPORT.md` | "+0.4" → "+0.3" (text and table) |
| `ml/reports/v7/make_docs.py` | the generator of the accuracy report now computes that difference from exact photograph counts (otherwise a regeneration would reintroduce +0.4); parse-checked only |
| `docs/V7_FINAL_COMPLETION_REPORT.md` | this file (new) |
| `ml/reports/v7/final_smoke.json` | overwritten by the smoke run (the previous copy is in `backups/pre_v7_final2/`) |
| `ml/reports/v7/final_completion_pass2/` | new evidence folder |
| `backups/pre_v7_final2/` | new backup of every file above that existed, with `HASHES.sha256.txt` (the earlier `backups/pre_v7_final/` and `backups/pre_v7/` are untouched) |

Not changed: `V7_FINAL_REPORT.md`, `V7_MANUAL_TEST_CHECKLIST.md` (both reviewed: consistent with the measured numbers; the manual checklist is complete and stays the human test procedure).

## 3. Deck review (`Plantify_Final_Presentation.pptx`)
**How it was checked.** PowerPoint's own COM automation worked in this pass: all 20 slides were exported to PNG (1600 × 900) before and after the edits and each was looked at (`final_completion_pass2/slides/`). All slide text, speaker notes and the four embedded charts' data were extracted (`deck_text_extract.txt`) and compared with `ml/reports/v7/deck_numbers.json` and the raw evaluation outputs. A text diff of the old and new deck shows **only** the intended edits below.

**Edits (all wording / layout; no number changed):**
1. Slide 2: "about 80 % on real photographs" → "on the real **development** photographs".
2. Slide 5 and 8: the fourth box ended 0.04–0.09 in beyond the right margin; the rows are re-spaced to end exactly at the margin.
3. Slide 7: the bar chart started at 40 (exaggerates differences); now starts at 0 and says so in its title. The "equals ViT" difference was printed as 0.4 next to bars reading 70.9 and 70.6; the exact value is **+0.3 = one photograph of 289** (the stored delta 0.0035 is 1/289 = 0.00346 rounded to four decimals and then rounded again; the reports had the same artefact, corrected above).
4. Slide 9: "Unsuitable image … 75.3 % right" read as if a diagnosis were given; now "75.3 % right **if analysed**".
5. Slide 18: the chart's H10 / H11 bars are labelled "(dev. set)"; only H12 was run once on the final code.

**Slide-by-slide result (after the edits):** all 20 slides render without text overflow or clipped text; titles, charts, cards and page numbers are aligned; no slide states or implies 90 % real-world accuracy or calls a development figure an independent test (scan for "90", "independent", "real-world", "test accuracy": every hit is a negation or a qualification). Remaining cosmetic points (not fixed, none affects meaning): cards on slides 6, 10, 11 and the lower third of slide 20 have unused space; the bar labels "78.2" and "80.25" on slide 7 sit close together but are legible.

**Not done:** presentation mode with speaker notes, a projector / second screen, and `docs/check_deck_fit.py` (not run; PowerPoint's own rendering was used instead).

**Rebuild command (needs pptxgenjs, which is not in the project):** `NODE_PATH=<node_modules> PPTXGEN_PATH=<node_modules>/pptxgenjs node docs/build_presentation_v7.js`. Without `NODE_PATH` the theme step fails and the output is an un-themed file (4× larger): check the size (≈ 112 KB) after rebuilding.

## 4. Required figures — reconciled with the reports
| Quantity | Value in deck, docs and reports | Raw source (checked) |
|---|---|---|
| Development set | 2,263 photographs, **80.25 %** (CI 78.6–81.8) | `deck_numbers.json` `dev.fusion.acc` = 0.8025, ci 0.7856–0.8184 |
| Two collections never seen in training (DigiGreen + PlantDoc test) | **289** photographs, **70.9 %** (CI 65.5–75.9) | `eval/summary.json` n = 289, fusion 0.7093, ci 0.6545–0.7587 |
| Confirmed | **98.4 %** accurate, **16.1 %** coverage (365 / 2,263) | `deck_numbers.json` tiers: acc 0.9836, share 0.1613 |
| Probable | **88.1 %** accurate, **24.1 %** coverage | acc 0.8807, share 0.2408 |
| Other tiers | Uncertain 40.7 % (68.4 %), Possibly unsupported 4.5 % (97.0 %), Unsuitable 14.7 % (75.3 % right if analysed) | same |
| False confirmation | 0.62 % of 962 unsupported-crop photographs; 2.7 % of 1,500 unsupported-condition photographs | `negatives.v4_unsupcrop_test`, `negatives.unsup_test` |
| Assistant | H12: 36 / 37 = 97.3 % (CI 86.2–99.5), checked against the category counts in `rag_h12_final_v7.json` (26/26, 1/2, 3/3, 6/6); 73/73 refusals and 181/181 citations are `deck_numbers.json` aggregates over H10–H12 (not recomputed here) | |

Corrections found while reconciling (see §2): "+0.4" → "+0.3"; "0.8 %" → "0.62 %" (viva notes); "63" → "59" Apple → Cherry confusions (limitations). Statements that are **not** claimed anywhere: 90 % real-world accuracy; development figures as independent results. One in-app caution found in that pass: the result page's "Three different numbers" panel printed **92.1 %** from the consumed sealed grape-only test inside a running sentence. **Superseded:** it is now shown only in a separate box labelled as a historical, grape-only, 3-of-36-class result (§9).

## 5. Tests actually executed in this session
| Test | Result | Evidence |
|---|---|---|
| pytest (full suite, backend stopped) | **448 passed, 0 failed**, 7 warnings (a tokenizer FutureWarning), 442.55 s | summary line `448 passed, 7 warnings in 442.55s (0:07:22)`, exit 0 (the earlier part of the pass logged 448 passed in `final_completion/pytest.log`) |
| Vitest | **104 passed**, 6 files, 0 failed | executed (summary line `Tests 104 passed (104)`) |
| Production build (`vite build`) | OK, 647 modules | executed |
| API smoke test against the live stack (`ml.reports.v7.final_smoke`) | **55 / 55 passed**, 0 failed, no HTTP 5xx (codes 200, 201, 400 only). First analysis after start-up 11.3 s, later ones 0.7–1.3 s | `final_completion_pass2/final_smoke_pass2.json` |
| Real-browser suites (headless Edge, real backend and models) | **178 / 178 passed**: V7 analysis 43, validation (`QA_MODEL=vit`) 18, reviewer features 58, original app 59; no console errors | `final_completion_pass2/qa/*.log` |
| Launcher start (`start_plantify.bat -Detach -NoBrowser`) | exit 0 in 20 s; backend ready on CUDA, Vite ready, browser → Vite proxy → Flask verified | executed (a first start, then a second start: see "double start") |
| Launcher stop (`stop_plantify.bat`) | stopped exactly the two recorded processes; ports 5000 / 5173 free; no backend or Vite process left; PID file removed | executed, with the result verified after the first and the last stop |
| Launcher double start | the second start stops the recorded stack and starts a fresh one (restart); health OK | executed |
| Protected-file hash verification | 2,273 of 2,274 unchanged; only `analysis_config_v3.json` differs (deliberate) | executed |
| Rendering of the 20 slides through PowerPoint + text / chart-data extraction | done, before and after the edits | `final_completion_pass2/slides/` |

Totals executed this session: pytest 448 + Vitest 104 + browser 178 + smoke 55 = **785 automated checks, 785 passed, 0 failed**. The earlier part of the completion pass ran the same suites with the same totals (logs in `final_completion/`); I re-ran them rather than rely on those logs. Not re-run: the 36-request concurrency test and the repeated-inference test of the V7 run (their results — 36/36 and 15/15 per model — are quoted from `V7_TESTING_REPORT.md` and were not re-executed).

## 6. Manual checks completed (by me, scripted, no human or hardware)
* Lecturer workflow on the live stack through the real browser and the real API: Detect → photo-check advice → analysis of the **six demonstration photographs** (confirmed disease, confirmed healthy, probable, uncertain, unsupported plant = coffee, non-plant): all six land on the tier the demo script states (smoke test, asserted per tier); both models return 36 class scores in class-mapping order, fusion block and one map per model; no unconfirmed result shows a treatment plan; the tier card, fused confidence against the 94.8 % threshold, model comparison, both maps, cited guidance and the "development evidence, not independent" wording were seen in the full-page screenshots of the Confirmed and Probable results.
* Assistant: ordinary question, misspelling, follow-up with the diagnosed class, comparison, and four refusals (price, dose, disease outside the 36 classes, invented citation) all as expected.
* API robustness: tiny image and a text file → HTTP 400 with a clear message (never 500); non-plant image → Unsuitable; history, feedback (stored as pending), performance and external-evaluation endpoints → 200.
* Launcher start / stop / restart behaviour (§5), and the demo script's "if something goes wrong" table corrected to what was measured.
* Responsive layout at 375 px and 768 px: no horizontal page scroll on any checked page (browser suites).
* Housekeeping: `backend/instance/history.db` and `feedback.db` were copied before the tests and restored afterwards; final hashes `9d41a91c…` and `c65d8d94…` equal the values recorded before the pass (`final_completion/instance_db_before.sha256`). A probe I ran to see whether analyses are persisted (they are: 248 → 249 rows, feedback 14 → 15) was removed by that restore. No headless browser or backend process of mine is left running.

## 7. Manual checks still pending (a human, a webcam or a phone is required — none of these was performed)
Full procedure in `V7_MANUAL_TEST_CHECKLIST.md`, short list in `V7_FINAL_CHECKLIST.md` §D.
1. **Laptop webcam**: Detect → Use the camera → Allow → capture → analyse (C1–C2); camera permission blocked → clear message and upload fallback (C3); camera indicator light off after Retake / leaving the page (C4). Only an emulated camera was tested.
2. **Phone**: upload a portrait photograph from the camera roll over the same Wi-Fi (`npm run dev -- --host`, trusted network only) → upright orientation and a result page (C5); layout in a real mobile browser (C6). Only emulated viewports were tested.
3. **Deliberately bad real photographs**: blurred, dark, tiny, glare, far away, several leaves, non-plant (B1–B7). Quality handling was measured on synthetic degradations, not on real camera handling.
4. **Two timed dry runs** of `V7_FINAL_DEMO_SCRIPT.md` (ideally before another person), including the deck in **PowerPoint presentation mode** with the speaker notes and the projector / second screen.
5. On the day: free RAM ≥ 1 GB (the machine often has less), laptop on mains, one warm-up analysis before the lecturer arrives.
6. Outside this pass's reach: agronomist review of the knowledge base and of `backend/kb_proposed_corrections.json` (5 items); a **new sealed set** of expert-labelled photographs (≥ 60 per class, ≥ 2 farms, several phones) before any new accuracy claim.

## 8. Remaining defects and limitations
No failing test and no known functional defect in the executed checks. Open items, all disclosed in `V7_KNOWN_LIMITATIONS.md`:
* 80.25 % (development) and 70.9 % (never-seen collections, 289 photographs) are far from 90 %; no independent real-world test set exists; only ≈ 16 % of photographs are Confirmed; unsupported plants cannot be reliably detected (AUC 0.84); fusion only equals ViT alone on never-seen collections; four classes have no development photograph; the blocking quality checks are conservative (5 % of undamaged photographs declined); no several-leaf detection; the assistant is weak on free paraphrase; the knowledge base is unreviewed; no phone / webcam test.
* The first analysis after start-up takes 11–16 s (model loading): warm up before the demonstration.
* Minor: cosmetic white space on four slides; the deck cannot be rebuilt without installing pptxgenjs (the .pptx itself needs nothing). (The 92.1 % panel item that stood here was fixed in the later pre-demo corrections pass, §9.)
* A fresh backend writes analyses and feedback to the real `backend/instance` databases (as designed). Rows created while rehearsing stay in the history page; the clean state of both databases at the end of this pass is saved in `backups/pre_v7_final2/db_clean_state/` (stop the stack, copy the two files back over `backend/instance/` to reset before the viva).
* Observation not explained: the browser and smoke runs of this pass, made against the stack that was already running when the pass began, did not change the two database files, whereas a backend started fresh by me does write to them. The likely cause (the earlier backend was started with database paths redirected) was not verified. **Investigated again in §9: still not reproducible and still not explained; every backend I started wrote to `backend/instance/`.**

## 9. Pre-demo corrections pass (later on 17 Nov 2026)
*Scope kept: no model, checkpoint, threshold, fusion weight, tier rule or evaluation result was changed; no backend file was edited; the 14-crop / 36-class scope is unchanged. Protected-file verification re-run at the end: **2,274 recorded, 1 changed** — still only `backend/analysis_config_v3.json` (the deliberate V7 change). Raw observations: `ml/reports/v7/final_prefinal_corrections/FINDINGS.txt`; logs: `…/qa/` (first run and re-run), `…/qa_final/` (final clean run), `…/panel_crop.png` (the panel as rendered).*

### 9.1 The "Three different numbers" panel and the 92.1 % (tasks 1–3) — fixed
* **Source.** The number is one sentence, "On the sealed locked test (3 of 36 classes had enough independent images to be evaluated: all grape) pooled accuracy was 92.1% (95% CI 91.0–93.1%) …", inside the `headline` of `backend/field_summary_v3.json`. The V7 code in `analysis_service.external_summary()` keeps that sentence verbatim, and the panel (`AccuracyNotions` in `AnalysisPanels.jsx`) printed the whole headline as one paragraph.
* **Original scope (verified in `ml/realworld/locked_eval/` and `docs/ACCURACY_REPORT.md`).** Policy `vit_v3` = ViT-B/16 v3 **alone** (before fusion). The sealed set was frozen 2026-11-15 23:13:36 and opened once (one entry in `access.log`). It had **3 evaluable classes, all grape** (2,440 of 2,555 sealed images): Esca 89.6 %, healthy 99.1 %, **Black rot recall 61.1 %**; the other 33 classes could not be evaluated. The set is consumed.
* **Change.** The panel now splits that sentence off. The development-set sentence (80.25 %, 16.1 % Confirmed, 98.4 % of those correct) stays in the normal paragraph with no 92.1 % in it. The sealed sentence appears only in a dashed box headed **"Historical result — grape only (3 of 36 classes). Not Plantify's overall accuracy."**, with the explanation (earlier single-model version, measured once on 15 Nov 2026, now used up, says nothing about the other 33 classes, other crops or the current system) and the original sentence quoted. The stored headline, `field_summary_v3.json` and every evaluation file are untouched. If a headline contains no such sentence, no box is shown.
* **Evidence.** 4 new Vitest tests; 1 new real-browser check (`pre-demo fix: …`, passed in every browser run); the rendered result is in `panel_crop.png`.

### 9.2 Database paths and write behaviour (task 4) — no configuration change; the earlier observation is still unexplained
* Paths are `PLANTIFY_HISTORY_DB` / `PLANTIFY_FEEDBACK_DB` with the defaults `backend/instance/history.db` and `feedback.db` (`backend/config.py`). No `PLANTIFY_*` variable exists in the process, user or machine environment; the launcher, the smoke script and the browser scripts set none; `Config` resolves to `C:\Users\Keerthana S\Desktop\spare\backend\instance\…`.
* **Freshly started backend** (launcher, `python -m backend.app`): an analysis changed `history.db` (248 → 249 rows, new hash) and a feedback post changed `feedback.db` (14 → 15 rows); the browser suites changed `history.db` again. Fresh backends therefore write to the real instance databases, as designed. Two facts explain "no visible change" in some situations: history is saved **only for Confirmed results** (with `save_history` true and a valid client id, `analysis_routes.py:42`), and the SQLite file keeps its size (225,280 bytes) while rows are added, so only its hash and modification time change.
* **The backend that was already running at the start of the previous pass** no longer exists and was started before that pass began, so its environment cannot be inspected. I could not reproduce a backend that does not write, so **why it differed is not established**. I did not modify any database configuration. Before the viva, reset the databases as in the manual checklist §0.6 (`backups/pre_v7_final2/db_clean_state/`).
* Housekeeping: both databases were restored at the end of this pass from that clean copy; hashes `9d41a91c…` (history) and `c65d8d94…` (feedback) equal the values from before the pass.

### 9.3 Manual test checklist (task 5) — made executable; still entirely unperformed
Checked step by step against the real UI strings and code. Corrections in `V7_MANUAL_TEST_CHECKLIST.md`:
* a new **§0 set-up**: close programs, start, **warm up**, stop, reset the databases, and how to mark results PASS / FAIL / NOT DONE;
* the camera steps named buttons that do not exist ("Allow → Use this photo → Retake") and now use the real ones: tab **Use the camera** → **Start camera** → *Allow* → **Capture photo** → **Analyse with evidence check**, plus **Stop camera**, **Retake photo**, **Try again**, **Upload a photo instead**, **Use the phone camera app**;
* C4 states that the camera is released right after Capture and on Stop / leaving the page (read in `CameraCapture.jsx`);
* the phone step (C5) gives the exact set-up (stop the launcher stack first, start the backend and `npm run dev -- --host`, firewall, `http://<PC-IP>:5173`); C5b covers the phone camera app, because the live preview does not start over plain `http` from another device; the tester records which path was used;
* B states that "blocking" means the *Problem* advice and that the Analyse button stays enabled;
* A3 states the 11–16 s cold start.
`V7_FINAL_CHECKLIST.md` was brought in line.

### 9.4 Demo script and the first-analysis delay (task 6) — verified and strengthened
`V7_FINAL_DEMO_SCRIPT.md` already told the presenter to warm up (§0 step 3, 11–16 s measured). It now also says **why** (the classifier checkpoints are loaded lazily on first use, `model_registry.py`; the assistant's text embedder too, `chatbot_service.py`), what to say if the warm-up was forgotten, that the warm-up should include one assistant question, and what to do if the first analysis is still running after about 60 s (see 9.6). The "Do not say" bullet and `V7_VIVA_NOTES.md` now describe the new historical box and give the answer to "the result page prints 92.1 %".

### 9.5 Tests actually executed in this pass
| Test | Result |
|---|---|
| Vitest (full) | **108 passed**, 7 files, 0 failed (104 + 4 new) |
| `vite build` | OK |
| Real-browser suites, final clean run on a freshly started stack (`qa_final/`) | **179 / 179 passed**: V7 analysis 44 (43 + 1 new), validation (`QA_MODEL=vit`) 18, reviewer features 58, original app 59; no console errors |
| Real-browser suites, first run in this pass (`qa/`) | analysis 44/44, validation 18/18, features 58/58, original app **56/59**: three assistant checks failed (see 9.6) |
| Original app suite, re-run | 59/59 (`qa/original_rerun.log`) |
| Original app suite on a cold stack (`qa/original_cold.log`) | **aborted by me**: the first legacy-model request stalled (9.6); 3 failures and a hang before the suite finished; I killed its processes |
| Launcher start / stop (several times) | worked each time; after the last stop: no listener on 5000 / 5173, no PID file, no QA process left |
| Protected-file hash verification | 2,273 of 2,274 unchanged (only `analysis_config_v3.json`) |
| Assistant answers queried directly through the API | the three questions of the failing checks returned the expected answer or refusal |

**Not re-run in this pass:** pytest (448 passed earlier today; no backend or Python file changed since), the 55-check API smoke test, the 36-request concurrency test and the repeated-inference test. The deck was not touched.

### 9.6 Defects and observations found in this pass (none fixed unless stated)
* **Original browser suite 56/59 on its first run — SUPERSEDED: cause established and the test helper corrected, see §10.B.** Original text of this bullet: The failing checks were the assistant ones (grounded answer, unsupported question, undocumented disease). The same questions answered correctly through the API, the screenshot of the later answer is correct, and two later runs passed 59/59. The suite reads the page a fixed 1.8 s after each question, so a slow answer would produce exactly this, but I have no timing from that run to prove it.
* **One long stall on a cold backend — investigated further in §10.A (note: the model that stalled was the laboratory ViT, key `vit`, not the `vit_legacy` reference model as written here).** Original text of this bullet: In the cold run of the same suite, the first single-model request for the *legacy* reference ViT took about **304 s** (`logs/backend.err.log`: model load started 13:00:53, response 13:05:57) with about 1.3–1.6 GB of free RAM. A controlled repeat on a fresh stack took 14.3 s; the evidence-checked analysis took 13.9 s cold and 0.67 s warm; the assistant's first question 1.2 s. The cause of the one long stall is unknown (memory pressure is a candidate, not shown). **Consequence for the viva:** warm up *before* the lecturer arrives and do not use the "preserved models" toggle in the demo; the demo script says what to do if it stalls.
* The new box is plain: a dashed outline with small text inside the first column of the panel. It is readable but not styled further.
* `dist/` was rebuilt by `vite build` (a build output; the dev server that the launcher uses does not read it).

### 9.7 Files changed in this pass
| File | Change |
|---|---|
| `frontend-react/src/components/AnalysisPanels.jsx` | `splitSealedSentence()` and the labelled historical box in `AccuracyNotions` |
| `frontend-react/src/styles/app.css` | three rules for the box |
| `frontend-react/src/test/accuracy_notions.test.jsx` | new, 4 tests |
| `frontend-react/qa/browser_qa_analysis_v7.mjs` | one new check |
| `frontend-react/dist/` | rebuilt (build output) |
| `docs/V7_MANUAL_TEST_CHECKLIST.md` | §0 set-up; corrected button names and steps; phone set-up; meaning of "blocking" |
| `docs/V7_FINAL_DEMO_SCRIPT.md` | warm-up reason and fallback; stall row; reworded 92.1 % bullet |
| `docs/V7_VIVA_NOTES.md` | new trap question about the 92.1 % on the result page |
| `docs/V7_FINAL_CHECKLIST.md` | test counts of this pass, camera step names, backup folder |
| `docs/V7_FINAL_COMPLETION_REPORT.md` | this section and three superseded remarks in §4 and §8 |
| `ml/reports/v7/final_prefinal_corrections/` | new evidence folder (logs, `FINDINGS.txt`, `panel_crop.png`) |
| `backups/pre_v7_final3/` | originals of the files above that existed (UI file, stylesheet, QA suite, six docs) and the clean database copies |

### 9.8 Still pending: a person, a webcam, a phone or a projector is required (none performed)
1. **Webcam** (manual checklist C1–C4): live preview, capture, permission blocked, indicator light off.
2. **Phone** (C5, C5b, C6): upload from the camera roll, phone camera app, real mobile layout.
3. **Bad real photographs** (B1–B7): blurred, dark, tiny, glare, far away, several leaves, non-plant.
4. **Projector / second screen and PowerPoint presentation mode** with the speaker notes; **two timed dry runs** of the demo script.
5. Outside this pass: agronomist review of the knowledge base; a new sealed set before any new accuracy claim.

## 10. Final reliability investigation (17 Nov 2026, evening)
*Written for the project owner and the examiners. Scope: only the two unexplained observations of §9.6. No model, weight, fusion, threshold, tier, dataset or application file was changed; the only edited code is one test helper (§10.B). Protected-file verification at the end: **2,274 recorded, 1 changed** (`backend/analysis_config_v3.json`, the deliberate V7 change). Raw evidence: `ml/reports/v7/final_reliability/` (`FINDINGS.txt` is the index; logs, counter CSVs, probe output, screenshots). Backup of the edited test file and of the docs: `backups/pre_v7_final4/`. Counter sampling used Windows performance counters once per second; the databases were restored to their clean state afterwards and no process of mine is left running.*

### 10.A Cold-start delay
**Confirmed findings (each with evidence)**
1. **Model loading is lazy; nothing is loaded at start-up.** `ModelRegistry.get()` (`backend/services/model_registry.py`) loads a checkpoint on first use; `create_app()` only preloads Python imports. After `start_plantify.bat` and before any request the backend log has **0** "loading model" lines, the GPU shows 138 MiB, and the backend process has a 627 MB working set (`v7_idle_after_start.log`). CLIP (plant-presence check) and the assistant's text embedder are lazy too.
2. **The normal V7 pipeline never loads the model that stalled.** The first V7 analysis loads `vit_rw_v3`, `mobilenetv2_rw_v3` and CLIP only (`v7_after_first_requests.log`): **14.15 s**, the second 0.57 s; GPU 2,160 MiB, backend working set 1,590 MB (`v7_cold_requests.txt`). The model with the ≈ 304 s stall was key **`vit`** = `ml/vit/runs/vit_b16_v1`, the laboratory-trained ViT-B/16 — not `vit_legacy`, as §9.6 and the question wrote. It is loaded only when a client asks for it explicitly (Detect → single-model mode → preserved models; the original browser suite does). The Compare page only reads stored reports.
3. **The slowness is caused by memory pressure and paging, and scales with it.** The machine has 8 GB RAM and only **0.2–0.7 GB available even at idle** (editor, browser, Claude open); its Windows pagefile is on **D:, a 5400 rpm hard disk**, while the project and models are on an NVMe SSD (C:). First request after a fresh start (model + CLIP):

| Condition | First request |
|---|---|
| nothing else running (API client only) | 13.2 s, 13.9 s, 14.3 s |
| browser suite running (trial 2) | 15.5 s |
| browser suite running, paging storm (trial 1: available RAM fell to 80 MB, up to 26,254 pages/s, D: busy for 1,000–9,800 %, Edge working set 1,270 → 516 MB) | **43.8 s** |
| API client + an extra 1.5 GB memory-hog process (artificial) | **452.3 s**, then 25.7 / 16.5 / 34.9 s for the next three requests |
| original event (no counters recorded) | ≈ **304 s** |

**What is and is not proven.** Proven: a cold first request is reproducibly 3× to 30× slower under memory pressure, with the pagefile disk saturated (counters in `trial1_counters.csv`, `hog1500_counters.csv`). **Not proven:** that memory pressure caused the original 304 s event — it is the explanation consistent with everything measured, but nothing was recorded at that moment, and a 300 s stall was not reproduced *without* an added hog. Not examined: antivirus scanning of the checkpoint files, GPU memory during a stall, whether an idle warm backend is paged out again.

**Decisions.** No start-up preloading or other change to start-up was made (it would only move the delay; out of scope; the warm-up step does it explicitly). The demonstration stays on the normal V7 pipeline. The demo script and checklist now say: free memory first, warm up with one analysis and one assistant question, re-run once just before the start, and how to recover from a stall.

**Reproduction steps.** (1) Stop all other programs you can; `start_plantify.bat -Detach -NoBrowser`; time `POST /api/disease/predict` with `model=vit` (a 13–15 s baseline); (2) restart and run `node qa/browser_qa.mjs` while a counter log runs (`Get-Counter '\Memory\Available MBytes','\Memory\Pages/sec'`); (3) restart, start a process that commits 1.5 GB (`ml/reports/v7/final_reliability/tools/hog.py`, which commits and touches 50 MB chunks; `sampler.ps1`, `trial.ps1`, `hogtrial.ps1`, `coldlegacy.py` and `coldtime.py` in the same folder are the scripts used; they contain absolute paths of this machine) and time the same request again.

### 10.B Intermittent assistant browser failures
**Confirmed findings**
1. **The three failing assertions** (`frontend-react/qa/browser_qa.mjs`, before the fix lines 105, 108, 112): "assistant: grounded answer with source", "assistant: unsupported question -> clear fallback", "assistant: undocumented disease -> no substitution". The dosage check passed.
2. **Mechanism (code + two reproductions).** The assistant page ignores a send while an answer is pending (`Assistant.jsx`: `if (!question || busy) return`; the Ask button is `disabled` while busy). The suite waited a fixed 1.8 s after each click. When the first answer takes longer than ≈ 1.95 s: question 1 is asserted while the page still shows "Searching the knowledge base…" (fail; the first run's screenshot `final_prefinal_corrections/qa/original/assistant_answer_desktop.png` shows exactly that); question 2 is typed, the click hits a disabled button and is not sent (fail); question 3 is sent after the first answer has arrived (pass); question 4 is ignored again (fail).
   * **Reproduction (a):** fresh stack + the suite: **55/59**, all four assistant checks failed; the backend log shows **exactly one** `POST /api/chatbot/ask` (answered about 14 s after the page opened) although the suite had clicked four times (`trial1_backend.err.log`, `trial1_original.utf8.log`).
   * **Reproduction (b), controlled:** `frontend-react/qa/probe_assistant_timing.mjs` replays the same four questions and assertions and delays the API response by a chosen time (DevTools interception; backend untouched). 0 ms delay, original wait: 4/4. **3 s delay, original wait: 1/4 — questions 1, 2, 4 fail, 3 passes, the buttons for 2 and 4 were disabled, only 2 questions reached the server (the pattern of the 56/59 run).** 3 s delay, wait-for-the-answer: 4/4, 4 requests at the server (`probe/probe_output.txt`).
3. **Browser versus API:** the same four questions answered correctly through the API (answers and refusals as expected, `ask` output of the previous pass) and in the browser whenever the page waited; the failures were never wrong answers.
4. **Why the first answer is slow:** first assistant answer after a cold start measured 1.18 s, 3.76 s, 2.49 s, 6.27 s (and ≈ 14 s under paging); later answers 0.02–0.3 s. The lazy text embedder (`chatbot_service._ensure_emb`) is the likely cost; it was not profiled on its own. The failing first run's backend log no longer exists, so its exact latency is unknown; the mechanism, not that number, is established.

**The change (test helper only; backup `backups/pre_v7_final4/frontend-react/qa/browser_qa.mjs`).** `ask()` now waits until the previous answer has finished, sends, and waits (≤ 120 s) until one more assistant message or an error banner has rendered; it prints the latency as a `NOTE`. **The four assertions, their regular expressions and the suite's count (59) are unchanged;** if no answer ever arrives the assertion still fails (the page text is returned as it is). Result on a cold stack: **59/59**, first answer 2,492 ms — which the old 1.8 s wait would have failed — then 270–290 ms. The probe is kept as a diagnostic (`qa/probe_assistant_timing.mjs`, not part of any pass/fail suite).
**Weakness found in the unchanged assertion (not changed, because the instruction was not to alter assertions):** "undocumented disease -> no substitution" matches `no information about "scab"|will not guess`, but the assistant's real answer to "What causes apple scab?" is "'apple scab' is not one of the 36 crop / condition classes … I will not answer it …" (which matches neither). The check therefore passes only because the text "will not guess" is still on the page from the answer to question 2; it does not test question 4's own answer. A stricter version would test the last assistant message for the actual refusal wording; I recommend that change but have not made it.
**Residual risk:** other fixed sleeps in the suites (`browser_qa.mjs` 116/124/127, `browser_qa_analysis.mjs` 85, `browser_qa_features.mjs` 87/138/198, `browser_qa_validation.mjs` 119) follow navigation or UI actions rather than a pending request; none failed in any run and none was changed. **Not a product defect:** a human simply waits for the answer; the page shows a spinner.

### 10.C Tests executed in this investigation
| Test | Result |
|---|---|
| Original browser suite, fresh stack, **before** the helper change | **55/59** (four assistant checks) — reproduced the failure |
| Probe, 4 configurations (delay 0 / 3 s × original / waiting) | 4/4, **1/4**, 4/4, 4/4 as stated above |
| Original browser suite, cold stack, **after** the change | **59/59** |
| All four browser suites in sequence on a fresh stack, after the change (`qa_final2/`) | **179/179**: analysis 44, validation 18, features 58, original 59 |
| Cold-request timings (several fresh starts) and counter sampling | table in §10.A |
| Protected-file hash verification | 2,273 of 2,274 unchanged |
Not re-run: pytest, the API smoke test, Vitest (no application code changed since the previous pass; Vitest was 108 passed there).

### 10.D Files changed in this investigation
`frontend-react/qa/browser_qa.mjs` (the `ask` helper); `frontend-react/qa/probe_assistant_timing.mjs` (new diagnostic); `docs/V7_FINAL_COMPLETION_REPORT.md`, `docs/V7_KNOWN_LIMITATIONS.md` (items E22–E23), `docs/V7_FINAL_CHECKLIST.md`, `docs/V7_FINAL_DEMO_SCRIPT.md` (stall row); `ml/reports/v7/final_reliability/` (evidence, browser profile caches deleted); `backups/pre_v7_final4/`. Nothing else.

### 10.E Unresolved questions
1. What exactly happened during the original ≈ 304 s stall (memory pressure is consistent, not proven).
2. Whether a warm backend is paged out again after a long idle time with other programs running (so a stall could return after the warm-up).
3. Whether antivirus scanning contributes to cold loads.
4. The exact latency of the first assistant answer in the first 56/59 run.
5. Whether to tighten the "undocumented disease" assertion (see the weakness above).

### 10.F Is the normal V7 lecturer demonstration safe to proceed with?
**Yes, conditionally.** The normal V7 pipeline loads nothing at start-up, is fast once warm (≈ 0.6 s per analysis), never touches the model that stalled, and every automated check passes (179/179 browser checks, 108 Vitest earlier today, 448 pytest and 55/55 smoke earlier today). It is *not* safe to start cold on a memory-starved machine: **close other programs, check available memory, warm up with one analysis and one assistant question before the lecturer arrives, and run one more analysis just before the start.** If the warm-up analysis takes more than about a minute, restart and free more memory before going on.

**Manual checks that remain (nobody has performed them):** laptop webcam (capture, permission blocked, camera light) and phone upload / phone-camera-app / real mobile layout (manual checklist C1–C6); deliberately bad real photographs (B1–B7); PowerPoint presentation mode and projector with the speaker notes; two timed dry runs of the demo script, the first on a **cold** start on the presentation machine; outside this pass, agronomist review of the knowledge base and a new sealed test set before any new accuracy claim.

## 11. Final pre-lecturer validation (17 Nov 2026, late evening)
*Written for the project owner and the examiners. Scope: V7 frozen — no model, weight, fusion, threshold, tier, dataset or application file changed. Edited: one browser test and its helper module, the wording of three documents, two new documents. Protected-file verification at the end: **2,274 recorded, 1 changed** (`backend/analysis_config_v3.json`, the deliberate V7 change); the deck file is byte-identical to the one verified in §3 (SHA-256 `28043de6…`). Evidence: `ml/reports/v7/final_validation/`. Backups of every file changed: `backups/pre_v7_final5/`. The databases were restored to the clean state afterwards; no process of mine is left running.*

### 11.1 The weak "undocumented disease" assertion — fixed
* **Problem (from §10.B):** the check matched `no information about "scab"|will not guess` against the whole page text. The assistant's real answer to "What causes apple scab?" contains neither phrase, so the check passed only on the earlier "…so I will not guess" of the France question.
* **New check** (`frontend-react/qa/browser_qa.mjs`, logic in the new `frontend-react/qa/assistant_checks.mjs`): the page is **reloaded** so the conversation is empty (the check verifies this: 0 messages), the apple-scab question is submitted, the suite **waits for the new answer**, and only the **last assistant message** is judged. It must be marked as a fallback, carry no "from the knowledge base" badge, cite **no source**, name apple scab, use refusal wording (the V7 wording "is not one of the 36 crop / condition classes … I will not answer it", or either wording the old check accepted), and contain no symptoms / treatment / prevention block; and exactly **one** assistant answer must be on the page. Nothing was removed or weakened: the old wording is still accepted, but only in the right place. The suite's count stays 59.
* **Self-test** (`node qa/assistant_checks.selftest.mjs`): **10 / 10** — it accepts the real refusal and the older wording and **rejects** the leftover France answer (the old vacuous pass), a grounded substitute answer about another disease, refusal wording with a source, with a grounded badge, or without the fallback mark, an answer that names the disease but does not refuse, a refusal followed by a treatment block, and an empty page.
* **Real browser, real backend:** `PASS … emptyBefore=true answers=1 refusal of the new answer verified | No grounded answer 'apple scab' is not one of the 36 crop / condition classes …` (`final_validation/qa/original.log`).
* **Not done:** a browser-level negative control (making the live assistant return a wrong answer) was not run; the negative cases were exercised only through the self-test of the same function. The other three assistant assertions (grounded answer, France fallback, dosage) were **not changed** and still read the whole page text; the first can also match the user's own question bubble. They are less strict than they could be. **Superseded by §12.2: all four assistant assertions are now isolated and judged on their own answer.**

### 11.2 Tests executed
| Test | Result |
|---|---|
| Assertion self-test | **10 / 10** |
| Vitest (full) | **108 passed**, 7 files, 0 failed |
| `vite build` | OK (≈ 3.7 s) |
| Real-browser suites on a freshly started stack | **179 / 179**: V7 analysis 44, validation (`QA_MODEL=vit`) 18, reviewer features 58, original app 59 (first assistant answer 899 ms, later 260–270 ms); no console errors |
| API smoke test on the live stack (`ml.reports.v7.final_smoke`) | **55 / 55**, no HTTP 5xx (200, 201, 400 only) |
| Launcher: stop → timed start → health → stop | start **18 s** (exit 0); health OK directly and through the Vite proxy (the browser path); stop left no listener on 5000 / 5173, no PID file, no QA or backend process |
| Normal V7 workflow, six demonstration photographs through `/api/disease/analyze`, cold and warm | all six on the expected tier both times: Confirmed ×2, Probable, Uncertain, Possibly unsupported (coffee), Unsuitable (non-plant). **Cold:** first analysis **15.7 s**, then 0.3–0.8 s; **warm:** 0.3–0.6 s. Assistant: cited answers 0.5 s cold / 0.03 s warm; price and dose questions refused |
| Deck figures against raw files and V7 reports (`verify_deck_figures.py`) | **35 figures, 0 problems** (§11.3) |
| Protected-file hash verification | 2,273 of 2,274 unchanged |
**Not re-run in this pass:** pytest (448 passed earlier today; no Python or backend file changed since), the concurrency and repeated-inference tests, the manual checks below.
Available memory during the run was again low (166 MB right after start, 349 MB after the cold path); nothing stalled.

### 11.3 Presentation figures against the V7 reports
Every figure printed in the 20 slides, their notes and the four charts' data was searched for in the deck and in the raw result files (`deck_numbers.json`, `eval/summary.json`, `rag_h12_final_v7.json`) and the V7 reports (`deck_figures_check.txt`, `verify_deck_figures.py`). **All 35 agree:** development 2,263 photographs, **80.25 %** (CI 78.6–81.8); never-seen collections **289** photographs, **70.9 %** (CI 65.5–75.9; ViT alone 70.6 %); Confirmed **98.4 %** at **16.1 %** (365 photographs); Probable **88.1 %** at **24.1 %**; Uncertain 40.7 % (68.4 % right, top-3 93 %); Possibly unsupported 4.5 %; Unsuitable 14.7 % (75.3 % right if analysed); false confirmation of unsupported crops **0.62 % of 962**; threshold 94.8 %; detector AUC 0.84; Apple healthy → Cherry healthy **59**; 181,138 audited images; assistant H12 **36/37 = 97.3 %** (CI 86.2–99.5), refusals **73/73** (32 + 22 + 19) and citations **181/181** (77 + 55 + 49), recomputed from `V7_RAG_EVALUATION.md`. The deck contains no unqualified claim of 90 % real-world accuracy (every "9x %" sentence is negated, or is a different measurement: laboratory, PlantVillage validation, a threshold, a tier interval, the assistant) and no development figure called independent.
Two notes: (1) **slide 19 shows the test counts of the V7 run (448 pytest, 104 Vitest, 178 browser)**, which match `V7_TESTING_REPORT.md`; today's later runs are 108 Vitest and 179 browser. This is not an error but it is dated; the deck was **not** rebuilt (frozen, and the rebuild needs pptxgenjs). If asked, say "counts at the V7 run; four Vitest tests and one browser check were added afterwards". (2) The checker's first run flagged four items that were artefacts of the script (a rounding of 40.65 %, the threshold written as 0.948, "181 of 181" written with "of", and negated "90 %" sentences); the script was corrected, not the deck.

### 11.4 Documents prepared
* `docs/V7_MANUAL_EXECUTION_GUIDE.md` — concise route through the human-only checks (webcam and permissions, phone upload and phone camera app, mobile layout, dark / blurred / distant / non-plant photographs, PowerPoint presentation mode) with pass criteria and an empty results table. **Nothing in it has been performed.**
* `docs/V7_REHEARSAL_TIMING_SHEET.md` — cold-start and warmed-up rehearsal, segment times from the demo script, per-photograph tier table, decision criteria; machine reference times are filled in, **every "actual" cell is empty**.
* Correction found while writing the guide: the manual checklist said a tiny image is declined below **224 px**; the configured limit is **96 px** on the shorter side (blur: sharpness below 33.6; dark: mean brightness below 81 of 255). `V7_MANUAL_TEST_CHECKLIST.md` B1–B3 were corrected.
* `V7_FINAL_CHECKLIST.md` and `V7_KNOWN_LIMITATIONS.md` (item E23) were updated.

### 11.5 Pass / pending
| Item | Status | Evidence |
|---|---|---|
| Apple-scab assertion fixed and isolated | **PASS** (executed) | §11.1, `final_validation/qa/original.log`, self-test 10/10 |
| All browser suites | **PASS** 179 / 179 | `final_validation/qa/` |
| Vitest + production build | **PASS** 108 / 108, build OK | `vitest_summary.txt`, `vite_build_summary.txt` |
| API smoke test (normal V7 workflow) | **PASS** 55 / 55 | `final_smoke_validation.json` |
| Launcher start / health / stop | **PASS** (18 s start; clean stop) | `launcher_start.txt`, `launcher_stop_*.txt` |
| Six demo photographs, cold and warm | **PASS** (all expected tiers) | `demo_timing_cold.txt`, `demo_timing_warm.txt` |
| Deck figures vs raw files and V7 reports | **PASS** 35 / 35 (slide 19 dated, see §11.3) | `deck_figures_check.txt` |
| Protected files | **PASS** 2,273 / 2,274 (only the deliberate config) | `snapshot_hashes verify` |
| Manual checklist reviewed; execution guide and timing sheet written | **DONE** | §11.4 |
| Laptop webcam, permission blocked, camera light | **PENDING — needs a person** | guide §1 |
| Phone upload, phone camera app | **PENDING — needs a person and a phone** | guide §2 |
| Mobile layout on a real phone | **PENDING — needs a phone** | guide §3 |
| Dark / blurred / distant / non-plant real photographs | **PENDING — needs real photographs** | guide §4 |
| PowerPoint presentation mode, notes, projector | **PENDING — needs a person and a projector** | guide §5 |
| Rehearsal A (cold) and rehearsal B (warm), timed | **PENDING — needs the presenter** | `V7_REHEARSAL_TIMING_SHEET.md` |
| Agronomist review; new sealed test set | **PENDING — outside this project phase** | `V7_KNOWN_LIMITATIONS.md` |

### 11.6 Remaining defects and limitations
No failing test and no known functional defect. Open items: the cold start is slow and unpredictable when memory is short (14–16 s normally, 44 s once, §10.A; the original ≈ 304 s event is still unexplained); the first assistant answer after start-up is slower (0.9–6 s measured); three assistant browser assertions still read the whole page; (fixed in §12.2) slide 19 shows V7-run test counts; accuracy remains 80.25 % (development) and 70.9 % (never-seen collections), far below 90 %, with no independent test set; no physical webcam or phone test.

### 11.7 Recommendation
**The software and the evidence are ready for the lecturer demonstration; the presenter is not yet, because the two timed rehearsals and the PowerPoint presentation-mode check have not been done.** Automated verification is complete and passes (§11.2). What would make the demonstration fail is not a code defect but a cold or memory-starved machine, an unrehearsed script, or a projector problem. Before the day: do rehearsal A (cold) and B (warm) with the timing sheet, run the presentation-mode check on the real projector, and on the day free memory and warm up first (demo script §0). Webcam and phone tests are **not required to give the demonstration**, but until a person has done them the answer to "did you test it on a phone or a webcam?" is "no, only in an emulated browser", and that must be said.

## 12. Complete final validation pass (17 Nov 2026, night)
*Written for the project owner and the examiners. **Scope note:** the brief for this pass was cut off in the middle of section 3 ("… API and launcher — Run the 55"), so I executed sections 1–3 as received; whatever came after (presentation and lecturer-readiness parts) was not received and is not covered here beyond re-verifying the deck figures. Evidence: `ml/reports/v7/final_complete/`. Backups of every file changed: `backups/pre_v7_final6/`. V7 stayed frozen: **no model, weight, fusion value, threshold, tier, class scope or application file was changed**; `backend/app.py`, `analysis_service.py`, `chatbot_service.py`, `model_registry.py` and `analysis_config_v3.json` are byte-identical to the baseline taken at the start of this pass (`baseline.json`). Protected-file verification at the end: **2,274 recorded, 1 changed** (`backend/analysis_config_v3.json`, the deliberate V7 change). The databases were restored to the clean state; no process of mine is left running.*

### 12.1 Baseline (taken before any change)
`ml/reports/v7/final_complete/baseline.json`: 36 classes of 14 crops in `ml/data/class_mapping.json`; main workflow `vit_rw_v3` (ViT-B/16) + `mobilenetv2_rw_v3` (MobileNetV2); 20 pytest files, 7 Vitest files, 6 browser suites; SHA-256 of the key application, test, deck and database files. The deck is the same file as in §3 (`28043de6…`).

### 12.2 The one change: every assistant assertion now judges only its own, new answer
Last pass fixed the apple-scab check. The brief now asks that previous answers cannot satisfy **any** assertion, so the other three were tightened the same way (strengthened, nothing removed or weakened; the suite still counts 59):
* Each of the four questions is asked on a **freshly loaded assistant page** (the check verifies 0 earlier messages), the suite **waits for the new answer**, and only the **last assistant message** is judged (never the page text, which contains the user's own question and earlier answers). Exactly one answer must be on the page.
* **Grounded answer:** must be a knowledge-base answer with a **cited source** and be the tomato late-blight *Prevention* section (before: `Late Blight` and `Prevention` anywhere on the page, which the user's own question bubble could partly satisfy).
* **France question:** must be a fallback with no source and refusal wording. **Dosage question:** must carry the safety note ("I cannot provide dosages…") and contain **no dose-like quantity** (a number with g, kg, ml, l, oz, tbsp …; before, only the note was checked). **Apple scab:** as in §11.1.
* Files: `frontend-react/qa/browser_qa.mjs` (the assistant section), `frontend-react/qa/assistant_checks.mjs` (judging functions), `frontend-react/qa/assistant_checks.selftest.mjs`, new `frontend-react/qa/probe_assertion_negative_control.mjs`.
* **Self-test: 26 / 26** — each function accepts the real answer and rejects wrong, substituted and leftover answers (including the old vacuous France-answer pass and a question bubble with no answer).
* **Negative control in the real page: 14 / 14** (`negative_control.txt`): the assistant's API reply is replaced by a deliberately wrong reply (a fallback for the grounded question; right text without a source; a grounded answer for the France question; a dosage answer with "25 g of mancozeb per litre"; a dosage answer without the safety note; a substituted Cedar-apple-rust answer; the old France-style answer for apple scab), the page renders it, and the same extraction and judging as the suite is applied: **every wrong reply is rejected and every correct reply accepted.**
* **Real run:** all four assistant assertions pass on the real answers with `emptyBefore=true answers=1` (`qa/original.log`). One observation for the viva: the real dosage answer is the potato early-blight treatment section, which **names fungicide active ingredients (chlorothalonil, mancozeb …) but gives no rate**; the assistant's rule is "no dose", not "no product names".
* Still true (§11.1 said otherwise about the other three): **no assistant assertion reads leftover text any more.**

### 12.3 Tests executed in this pass
| Test | Result |
|---|---|
| pytest (full suite, stack stopped) | **448 passed, 0 failed**, 7 warnings (tokenizer FutureWarning), 516.86 s (`pytest.log`) |
| Vitest (full) | **108 passed**, 7 files |
| `vite build` | OK |
| Assertion self-test | **26 / 26** |
| In-browser negative control | **14 / 14** |
| Real-browser suites, freshly started stack: V7 analysis 44, validation (`QA_MODEL=vit`) 18, reviewer features 58, original app 59 | **179 / 179**, no console errors or uncaught exceptions in any suite |
| API smoke test on the live stack | **55 / 55**, no HTTP 5xx |
| Launcher: stop → timed start → health (direct and through the Vite proxy) → stop | start **18 s**; clean stop: no listener, no PID file, no leftover process |
| Normal V7 workflow, six demonstration photographs through `/api/disease/analyze`, cold and warm | all six on the expected tier both times (Confirmed ×2, Probable, Uncertain, Possibly unsupported, Unsuitable); first analysis **16.2 s** cold, then 0.3–0.6 s |
| Deck figures against raw files and V7 reports | **35 figures, 0 problems** (`deck_figures_check.txt`) |
| Protected files / application files | 2,273 of 2,274 unchanged / 5 key files byte-identical to the baseline |

### 12.4 Coverage of the requested checks (what actually exercised each)
| Requested check | Evidence from this pass |
|---|---|
| Backend startup, model loading, normal V7 inference | launcher health OK (device cuda); first analysis loads the two models and CLIP (§10.A); six photographs |
| Prediction tiers; unsupported-image handling | six photographs on the expected tiers; browser suites: 7 tier checks, 12 unsupported / non-plant / veto checks; coffee → Possibly unsupported; non-plant → Unsuitable |
| API error handling | smoke + suites: tiny image and text file → HTTP 400 with a message; the backend log of the whole run holds **610 × 200, 2 × 201, 14 × 304, 4 × 400, 0 × 5xx** — the four 400s are exactly those deliberate bad-input tests; no traceback or ERROR line |
| Treatment guidance | 12 browser checks whose names concern treatment guidance: symptoms, causes, prevention and treatment with sources only for a Confirmed result; none for Probable / Uncertain |
| Chatbot scope, RAG citations | the four assistant assertions (above); smoke: ordinary, typo, follow-up, refusals; browser: cited sources ≥ 1 on the grounded answer; pytest RAG regressions; evaluation reports unchanged |
| Frontend: navigation, upload, result display, confidence and threshold, Grad-CAM and attention rollout, chatbot, responsive layouts | 108 Vitest + browser suites: 5 navigation, 12 upload / preview, 20 confidence / threshold, 14 map checks, **30 responsive checks (375 px and 768 px)** |
| Console errors and network failures | console: 0 in all four suites. Network: from the backend side, no failed request except the four deliberate 400s. **Not recorded:** browser-side failed-request events (the suites do not log them), so a request that never reached the backend would not appear |

### 12.5 Pass / pending
| Item | Status |
|---|---|
| Baseline recorded; backups made | **DONE** |
| All four assistant assertions isolated, self-tested and negative-controlled | **PASS** |
| pytest 448, Vitest 108, build, smoke 55/55, browser 179/179 | **PASS** |
| Launcher start / health / stop; six demo photographs cold and warm | **PASS** |
| Deck figures vs reports (35/35); deck unchanged | **PASS** |
| Protected files; V7 frozen | **PASS** |
| Webcam, permission blocked, camera light | **PENDING — needs a person** (`V7_MANUAL_EXECUTION_GUIDE.md` §1) |
| Phone upload, phone camera app, real mobile layout | **PENDING — needs a phone** (guide §2–3) |
| Dark / blurred / distant / non-plant real photographs | **PENDING — needs real photographs** (guide §4) |
| PowerPoint presentation mode, notes, projector | **PENDING — needs a person and a projector** (guide §5) |
| Two timed rehearsals, cold and warm | **PENDING — needs the presenter** (`V7_REHEARSAL_TIMING_SHEET.md`) |
| The part of the brief after "Run the 55" | **NOT RECEIVED** — send it again if it contains further work |
| Agronomist review; new sealed test set | **PENDING — outside this project phase** |

### 12.6 Remaining defects and limitations
No failing test and no known functional defect. Open items are unchanged from §11.6 (slow and unpredictable cold start when memory is short — 14–16 s normally, 44 s once, ≈ 304 s once unexplained; first assistant answer after start-up slower; slide 19 shows V7-run test counts; accuracy 80.25 % development and 70.9 % never-seen collections, far below 90 %, no independent test set; no physical webcam or phone test) minus the three weak assistant assertions, which are fixed (12.2).

### 12.7 Recommendation
Unchanged: **the software and its evidence are ready for the lecturer demonstration; the presenter is not yet**, because the two timed rehearsals and the presentation-mode / projector check have not been done by a person. Do those, free memory and warm up on the day (demo script §0), and say plainly that webcam and phone were not tested on real hardware until you have done that.


---

# MASTER PASS (17 November 2026, evening) — redesign, RAG audit, accuracy audit, performance

*Everything above this line is the earlier V7 final record and is unchanged. This section records the master-pass work; details are in the seven new reports listed in § M7 and in `V7_FINAL_TEST_RESULTS.md`.*

## M1. What was done
* **Frontend redesigned** (all pages; design system, sidebar / top-bar shell, dashboard, upload, result, models, assistant, history, about) — `V7_UI_UX_REDESIGN_REPORT.md`, 82 before/after screenshots.
* **Result-page contradictions fixed** (Phase 6): ViT "94.8 % vs ≥ 96.5 % met" was a raw-vs-calibrated display problem (the rule is evaluated on the calibrated score); the fused score is no longer called the primary model's; "held-out test accuracy" → "Development-set accuracy (not independent)"; a stale 36.7 % baseline on the Models page is labelled as the earlier laboratory-trained baseline — `V7_PREDICTION_ACCURACY_AUDIT.md` § 5.
* **RAG audited**: extractive retrieval, **no LLM**; analysis path uses Qdrant + BGE-small, the assistant uses TF-IDF + rules — `V7_RAG_IMPLEMENTATION_AUDIT.md`; 37 new tests.
* **Accuracy audited**: figures re-computed from the raw confusion matrices; **no model, threshold, fusion weight, tier or class mapping changed**; improvements proposed, not implemented — `V7_MODEL_IMPROVEMENT_REPORT.md`.
* **Performance measured and one output-neutral optimisation made** (batched + cached evidence retrieval) — `V7_REALTIME_PERFORMANCE_REPORT.md`.
* **Repetition removed** — `V7_INFORMATION_ARCHITECTURE_REPORT.md`.

## M2. Measured results
| Item | Value |
|---|---|
| pytest | 489 passed (448 + 41 new) |
| Vitest | 118 passed (108 + 10 new) |
| Browser (real backend and models) | 179 / 179 |
| API smoke | 55 / 55 |
| Responsive sweep | 54 page audits, 0 overflow, 0 console errors |
| Start-up | 17.9 s / 18.1 s |
| First analysis after start-up | 14.7 s |
| Warm analysis | 258–314 ms (median 287 ms); with both attention maps ≈ 570 ms |
| Evidence retrieval | 188 ms → 89 ms → ≈ 0 ms (repeat); outputs identical |
| Assistant answer (warm) | 8–40 ms |
| Development-set accuracy, served fusion | 80.25 % (n = 2,263, **not independent**); 70.9 % on 289 never-seen photographs; 98.4 % among the 16.1 % confirmed |

## M3. Status by area
| Area | Status | Why |
|---|---|---|
| Frontend | **PASS** | all pages work; automated checks clean; every button is wired (no decorative buttons; "View result" deliberately not built) |
| Prediction pipeline | **PARTIAL** | works and is verified, but 80 % development / 71 % never-seen; 90 % not reached; no independent test; 6 of 36 classes have no reliable real-photograph evidence |
| RAG | **PARTIAL** | retrieval and citations verified (extractive, verbatim); no LLM; two separate pipelines; knowledge base not agronomist-reviewed |
| Performance | **PARTIAL** | 0.3 s warm; 15 s cold and far slower under memory pressure; no client-side timeout; speed-up partly confounded |
| Database | **PASS** | 249 history rows and 14 feedback rows identical to the baseline; test rows removed |
| Testing | **PASS** (automated) | 0 failures, nothing skipped; human-only checks listed in § M5 |
| Mobile | **PARTIAL (emulation only)** | 375 / 390 / 768 px emulated in a real browser; no physical phone |
| Lecturer readiness | **READY (software)** | presenter rehearsals, projector and webcam / phone checks remain with you |

## M4. Corrections to earlier figures in the deck
`docs/Plantify_Final_Presentation.pptx` was **not rebuilt** in this pass: its slide 19 still shows the V7-run counts (448 / 104 / 178); the current counts are 489 / 118 / 179. Its accuracy slides are unaffected.

## M5. Still human-only
Phone and webcam tests; presentation-mode / projector dry run; two timed rehearsals; agronomist review of the knowledge base; a new independent, expert-labelled test set; screen-reader and zoom checks.

## M6. Rollback
`backups/pre_v7_master/` holds the pre-pass source, tests, docs, databases and `HASHES.sha256.txt`. To revert the optimisation only, restore `backend/services/analysis_service.py` from there.

## M7. New and updated documents
`V7_UI_UX_REDESIGN_REPORT`, `V7_RAG_IMPLEMENTATION_AUDIT`, `V7_RAG_ENHANCEMENT_REPORT`, `V7_PREDICTION_ACCURACY_AUDIT`, `V7_MODEL_IMPROVEMENT_REPORT`, `V7_REALTIME_PERFORMANCE_REPORT`, `V7_INFORMATION_ARCHITECTURE_REPORT`, `V7_FINAL_TEST_RESULTS`; sections appended to the demo script, viva notes, known limitations, checklist and this report.
