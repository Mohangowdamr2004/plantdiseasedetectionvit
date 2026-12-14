# Plantify V7 — final checklist (17 November 2026)

*Written for the project owner. Status values are literal: **DONE** = performed in the final completion pass and the evidence is named; **PENDING-HUMAN** = needs a person, a phone or a webcam and has **not** been performed; **LIMIT** = known limitation, not a task. The detailed human test procedure is `V7_MANUAL_TEST_CHECKLIST.md`; the measured results of this pass are in `V7_FINAL_COMPLETION_REPORT.md`.*

## A. Before the demonstration (about 10 minutes, on the day)
| # | Item | Status |
|---|---|---|
| A1 | Close heavy programs (editor, extra browser windows, chat apps) and look at *Task Manager → Performance → Memory → Available*. The machine has 8 GB and its pagefile is on a slow hard disk: with ≈ 0.2 GB available and a browser open a cold model load took **44 s**; with ≈ 0.7–1.0 GB and little else running it took **13–15 s** (completion report §10). No threshold is proven; free as much as you can | PENDING-HUMAN |
| A2 | `start_plantify.bat` → "Plantify is running"; `http://localhost:5173` opens | start/stop verified in the final pass (see completion report §3); repeat on the day |
| A3 | Warm up: one analysis **and one assistant question** before the lecturer arrives (the models, CLIP and the assistant's embedder are loaded on first use; nothing is loaded at start-up). If the first analysis is still running after ≈ 60 s, stop, free memory, restart, warm up again. Run one more analysis just before the start (precaution, not measured) | PENDING-HUMAN |
| A4 | The six demonstration photographs open from the paths in `V7_FINAL_DEMO_SCRIPT.md` §0 | file existence checked; tier of each photograph checked through the API (completion report §4) |
| A5 | Deck opens in PowerPoint; presentation mode works; second screen / projector tested | rendered slide by slide through PowerPoint: DONE; presentation mode and projector: PENDING-HUMAN |
| A6 | Laptop on mains power, notifications off, browser zoom 100 % | PENDING-HUMAN |

## B. Deliverables
| File | Purpose |
|---|---|
| `docs/Plantify_Final_Presentation.pptx` | 20-slide deck; every number from `ml/reports/v7/deck_numbers.json` (builder `docs/build_presentation_v7.js`); speaker notes on every slide; the previous deck is `Plantify_Final_Presentation.pre_v7.pptx`, the pre-completion one is in `backups/pre_v7_final/`, the one before the last polish in `backups/pre_v7_final2/` |
| `docs/V7_FINAL_DEMO_SCRIPT.md` | 10-minute lecturer script, fallbacks, "do not say" |
| `docs/V7_VIVA_NOTES.md` | viva answers, exact-number table, trap questions |
| `docs/V7_FINAL_CHECKLIST.md` | this file |
| `docs/V7_MANUAL_EXECUTION_GUIDE.md` | the short route through the human-only checks (webcam and permissions, phone upload, mobile layout, dark / blurred / distant / non-plant photographs, PowerPoint presentation mode) with a results table; nothing in it has been performed |
| `docs/V7_REHEARSAL_TIMING_SHEET.md` | two-rehearsal timing sheet (cold start, warmed up) with machine reference times; the actual-time cells are empty |
| `docs/V7_FINAL_COMPLETION_REPORT.md` | what was changed, tests executed and their results, pending items, remaining defects |

## C. Numbers that must match everywhere (checked against `ml/reports/v7/deck_numbers.json`, `tiers.json`, `eval/summary.json`)
| Quantity | Value |
|---|---|
| Development set | 2,263 real photographs, 32 of 36 classes present; fused accuracy **80.25 %** (CI 78.6–81.8), macro-F1 77.5 |
| Two collections never seen in training (DigiGreen + PlantDoc test) | **289** photographs, **70.9 %** (CI 65.5–75.9) |
| Confirmed | **98.4 %** accurate, **16.1 %** of photographs (365 / 2,263) |
| Probable | **88.1 %** accurate, **24.1 %** of photographs (545 / 2,263) |
| Uncertain / Possibly unsupported / Unsuitable | 40.7 % (68.4 % right) / 4.5 % (97.0 %) / 14.7 % (75.3 %) |
| False confirmation | 0.62 % of 962 unsupported-crop photographs; 2.7 % of 1,500 unsupported-condition photographs |
| Confirmation threshold τ | 0.9481 (V6: 0.9514), re-fitted by the unchanged V6 rule |
| Fusion vs ViT alone, never-seen collections | 70.9 % vs 70.6 % = **+0.3 points (one photograph of 289)**, CI −3.5 to +4.2 (earlier drafts said "+0.4": a double-rounding artefact, corrected in this pass) |
| Apple healthy → Cherry healthy | 59 photographs with the served fusion (63 with the V6 views) |
| Tests (V7 run) | pytest 448, Vitest 104, browser 178, smoke 55/55, concurrency 36/36 |
| Tests (pre-demo corrections pass, 17 Nov) | Vitest **108** (104 + 4 new for the historical-result box), browser **179** (analysis 44 incl. 1 new check, validation 18, features 58, original 59); pytest and smoke were not re-run after that UI-only change (see completion report §9) |
| Tests (reliability investigation, 17 Nov) | browser **179 / 179** again on a fresh stack with the corrected assistant wait in the original suite (`ml/reports/v7/final_reliability/qa_final2/`); original suite alone on a cold stack **59 / 59**; before the correction the same cold-stack run gave **55 / 59** (four assistant checks, reproduced) and an earlier run 56 / 59; Vitest unchanged (108), no application code changed (completion report §10) |
| Tests (final pre-lecturer validation, 17 Nov) | Vitest **108 / 108**; `vite build` OK; browser **179 / 179** (analysis 44, validation 18, features 58, original 59) on a freshly started stack with the corrected apple-scab assertion (`ml/reports/v7/final_validation/qa/`); API smoke test **55 / 55**; the six demonstration photographs gave the expected tiers cold and warm; launcher start 18 s, stop clean; deck figures **35 / 35** reconciled with the raw files (`deck_figures_check.txt`); assertion self-test 10 / 10; protected files 2,273 of 2,274 unchanged (completion report §11) |
| Tests (complete final validation, 17 Nov night) | pytest **448 passed** (516.86 s); Vitest **108**; build OK; smoke **55 / 55**; browser **179 / 179** with all four assistant assertions isolated; assertion self-test **26 / 26**; in-browser negative control **14 / 14**; six demo photographs on the expected tier cold and warm; launcher start 18 s; deck figures 35 / 35; application files byte-identical to the baseline; protected files 2,273 of 2,274 (completion report §12; evidence `ml/reports/v7/final_complete/`) |
| **Not claimed** | 90 % (or any ≥ 90 %) real-world accuracy; development figures as independent test results |

## D. Human tests that are still pending (nobody has done these) — route and results table: `V7_MANUAL_EXECUTION_GUIDE.md`; timing: `V7_REHEARSAL_TIMING_SHEET.md`
| # | Test | Why a human is needed |
|---|---|---|
| D1 | Laptop webcam: Detect → tab *Use the camera* → *Start camera* → Allow → *Capture photo* → *Analyse with evidence check* → result tier (manual checklist C1–C2) | a physical camera; only an emulated camera was used |
| D2 | Camera permission blocked → clear message and "Upload a photo instead"; camera light off after Retake / leaving the page (C3–C4) | indicator light and OS permission dialogs cannot be observed headlessly |
| D3 | Phone: upload a portrait photograph from the camera roll over the same Wi-Fi (`npm run dev -- --host`, trusted network only) → upright orientation, result page (C5) | a phone |
| D4 | Phone-width layout in a real mobile browser: no horizontal scrolling (C6) | emulated viewport only was checked |
| D5 | Deliberately bad photographs: blurred, dark, tiny, glare, far away, several leaves, non-plant (B1–B7) | needs real camera shots (synthetic degradations were measured, not real handling) |
| D6 | Two full dry runs of the demo script with a timer, ideally in front of one other person — the first one on a **cold** start, to see the real warm-up time on the machine you will present on | human delivery; the cold-start time depends on that machine's free memory |
| D7 | Agronomist review of the knowledge base and of `backend/kb_proposed_corrections.json` (5 items) | domain expert |
| D8 | A new sealed set of expert-labelled photographs (≥ 60 per class, ≥ 2 farms, several phones) before any new accuracy claim | data collection |

## E. Known limitations (read before the viva; full list in `V7_KNOWN_LIMITATIONS.md`)
80.25 % development / 70.9 % never-seen; ~16 % confirmed; unsupported plants not reliably detected (AUC 0.84); fusion only equals ViT alone on never-seen collections; four classes have no development photograph; blocking quality checks are conservative (5 % of undamaged photographs declined); no several-leaf detection; assistant weak on free paraphrase; knowledge base not expert-reviewed; no phone/webcam test; no independent real-world test set.

## F. Preservation
Protected files (checkpoints, knowledge base, Qdrant store, class mapping, sealed-set records): hash-verified at the end of the V7 run (2,273 of 2,274 unchanged; only `backend/analysis_config_v3.json`, deliberately). The final pass re-verified them (completion report §6). Backups: `backups/pre_v7/` (V7 run), `backups/pre_v7_final/` and `backups/pre_v7_final2/` (the final completion pass, each with `HASHES.sha256.txt`) and `backups/pre_v7_final3/` (the pre-demo corrections: the original UI file, stylesheet, QA suite and docs, plus the clean database copies). Rollback to V6 serving: see `V7_FINAL_REPORT.md` §2.


---

## G. Master pass additions (17 November 2026, evening)

| # | Item | Status |
|---|---|---|
| G1 | pytest 489 passed; Vitest 118; build OK; browser 179 / 179; smoke 55 / 55 | **DONE** — `V7_FINAL_TEST_RESULTS.md` |
| G2 | Responsive sweep 375 / 390 / 768 / 1024 / 1440 / 1920: 0 overflow, 0 console errors; contrast 18 / 18 | **DONE** (automated emulation) |
| G3 | Result page shows raw and calibrated scores, fused confidence once, "Development-set accuracy (not independent)" | **DONE** — Vitest + browser |
| G4 | RAG: 37 tests, live probes; no LLM stated plainly in the demo and viva notes | **DONE** |
| G5 | Models and thresholds byte-identical to the baseline | **DONE** — hash list in `backups/pre_v7_master/` |
| G6 | Deck slide 19 test counts (448 / 104 / 178) not rebuilt; current 489 / 118 / 179 | **NOT DONE** — say the current numbers aloud or rebuild the deck |
| G7 | Open the "Passages retrieved from the vector database" fold and the cited file side by side during the demo | **PENDING-HUMAN** (rehearse once) |
| G8 | Physical phone and webcam tests; projector; two timed rehearsals | **PENDING-HUMAN** |
| G9 | New independent expert-labelled test set | **PENDING-HUMAN** (the only way to support any real-world accuracy claim) |
