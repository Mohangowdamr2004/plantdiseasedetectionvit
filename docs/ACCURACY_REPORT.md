# Plantify — factual accuracy report

## Final run (2026-11-16, evening) — two-model workflow, controlled experiments, RAG verification

Full tables: `docs/FINAL_RUN_EXPERIMENTS.md`. Raw files: `ml/reports/final_run/` (`eval/*.json`, `rag_two_models.json`, `repeat_test.json`, `logs/`).

| Question | Answer (measured) |
|---|---|
| Is the ≥ 90 % real-world classification target reached? | **No.** Development set (n = 2,263, 32 classes, **not independent**): ViT-B/16 v3 **76.4 %** (CI 74.7–78.1, macro-F1 74.7), MobileNetV2 v3 **70.9 %** (CI 69.0–72.7, macro-F1 67.4). Gap ≈ 12–14 points. |
| Did the controlled experiments close the gap? | **No.** 6 MobileNetV2 runs (control, strong augmentation, balanced sampling, one-cycle schedule, regularisation, gentle-backbone fine-tuning): best = control 71.1 %; every factor ≤ control. 2 ViT runs (control, regularised; 1 epoch each): 78.3 % / 78.0 % on `dev_test` but 76.6 % / 76.5 % on `val_policy` (baseline 77.2 %) — inside the noise, **nothing adopted**. |
| Independent evidence? | **None new.** The sealed set was not opened. No genuinely unseen source-held-out data exists locally (every source with photographs is already in training / development); the structure and validator for an expert-labelled collection were prepared (`ml/realworld/expert_collection/`) and its photographs, farms and expert approvals are an **external dependency**. |
| Two-model serving | ViT-B/16 (primary) + MobileNetV2 (secondary); the CONFIRMED rule is the unchanged v3 rule on the primary model, so no verdict changed (tests + browser QA). No probability averaging. |
| RAG, each model separately | 63 development photographs per model → 54 with a candidate (9 non-plant rejected) → 216 diagnosis-scoped questions per model: **216/216 grounded, scoped to the predicted disease's document, all citations from that document, answer blocks verbatim** for both models. The RAG context follows the model's candidate, so it is only as right as the candidate (top candidate = true class: ViT 70 %, MobileNetV2 60 % of these 63 photographs; CONFIRMED only for 11 / 9). |
| Defect found by this verification | With a diagnosis context, "How can it be prevented?" / "How is it treated?" were **refused** for 20/24 and 21/24 diseases (inflected words treated as undocumented topics). Fixed; regression tests added; held-out RAG sets unchanged (H3 28/30 = 93.3 %, H5 11/12 = 91.7 %, missing-information refused 8/12, citations 100 %). |
| Stability | Repeated inference: 15/15 identical outputs per model; 36 mixed concurrent requests (4 workers): 36 × HTTP 200, 0 × 5xx. |

**Limits that still apply:** accuracy over CONFIRMED photographs only is ≥ 90 % (97.4 %) at 13.6 % coverage (second pass); the answer-correctness and missing-information figures above come from small sets
(12–30 questions) that are now development data; no agronomist reviewed the knowledge base; no physical phone/webcam test (`docs/MANUAL_HARDWARE_TEST_CHECKLIST.md`).

---

**Two passes are recorded here. This section is the second pass (2026-11-16, autonomous sprint); the first pass (2026-11-15) follows unchanged below it.** Every number comes from a generated report named next to it; nothing was tuned on the sealed locked set (opened once on 2026-11-15 and not touched again: `access.log` still has its single entry) and no checkpoint was changed or retrained.

## S1. Bottom line (second pass)

* **The ≥ 90 % target is not reached for classification on real-world photographs, and no result in this project supports claiming it as a general figure.** Best development accuracy 79.1 % (ViT v2+v3 vote), serving model ViT v3 76.5 %; macro-F1 0.75 / 0.77. The development set is not independent. The only independent (sealed) result covers 3 of 36 classes.
* **Where ≥ 90 % is measured:** accuracy *among CONFIRMED* predictions (97.4 % at 13.6 % coverage, development), RAG answer correctness (93.3 % and 91.7 % on two fresh held-out sets, n = 30 and 12) and citation correctness (100 %).
* **Unsupported-image safety improved measurably** (two new gates): false CONFIRMED on a new, independent set of 962 photographs of unsupported crops fell from **2.2 % to 0.8 %** (ViT v3), at a cost of **3.1 points of development CONFIRMED coverage** (16.7 % → 13.6 %). Unsupported *conditions* of supported crops (apple scab read as cedar apple rust, …) are still falsely CONFIRMED at 4.4 %: a closed-set classifier cannot fix that.
* **Defects found and fixed this pass:** the single-model endpoint served MobileNetV2 v3 / CNN v3 on a different view than their policies were fitted on (confidence off by up to 0.26); EXIF orientation was never applied (phone photographs analysed sideways); cited knowledge-base passages were not shown for confirmed v3 results; the assistant answered unanswerable questions with unrelated text (0/12 correctly refused → 8/12) and chose the wrong section for two-intent questions.
* **Not done (and why):** no retraining — nothing found justifies it and its effect could not be measured independently (the sealed set is consumed; the development set is not independent); no real phone / webcam test (no device available); the Vitest timing flake could not be reproduced, so the timeout change is a mitigation, not a demonstrated fix.

## S2. Every target, one line each

Target for all rows: **≥ 90 %**. "Independent" = data that no model, threshold or gate was tuned on.

| # | Metric | Measured | Dataset, n | Independent? | Target met? |
|---|---|---|---|---|---|
| 1 | Accuracy, serving model ViT v3 | **76.5 %** (95 % CI 74.7–78.2) | development `v3_dev_test`, 2,263 | no (influenced earlier development) | **no** |
| 1b | Accuracy, best candidate (ViT v2+v3 vote) | **79.1 %** (77.4–80.8) | same | no | **no** |
| 2 | Macro-F1 (ViT v3 / vote) | **0.746 / 0.765** | same | no | **no** |
| 3 | Macro-precision (ViT v3 / vote) | **0.747 / 0.767** | same | no | **no** |
| 4 | Macro-recall (ViT v3 / vote) | **0.770 / 0.784** | same | no | **no** |
| 4b | Classes with F1 ≥ 0.90 | **4 of 29** (ViT v3) | classes with ≥ 30 images | no | **no** |
| 5 | Accuracy, ViT v3, sealed set | 92.1 % (91.0–93.1) | locked, **3 evaluable classes** (all grape), 2,440 of 2,555 | **yes, single use** | **only in that narrow scope**; Black rot recall 61.1 % |
| 5b | Macro-F1 / precision / recall, sealed set | 0.900 / 0.897 / 0.922 | locked, 13 classes present (only 3 with ≥ 30 images) | yes | **not citable** (10 classes have 6–20 images) |
| 6 | Accuracy among CONFIRMED, **after the new gates** | **97.4 %** (299/307) | development, 13.6 % coverage | no | **yes — at 13.6 % coverage only** (sealed set, before the gates: 97.6 % at 3.2 %) |
| 6b | Selective accuracy at a 92.5 % precision target | 90.9 % (89.0–92.5) at **47.0 %** coverage; macro-F1 among covered 0.857 | development | no | yes for accuracy; not adopted as the serving rule |
| 7 | False CONFIRMED, **independent unsupported crops** (to be minimised) | **0.8 %** (8/962), was 2.2 % (21/962) | new set, 9 unseen crops | **yes** (never used before; thresholds fitted on other crops) | reduced, **not zero** |
| 7b | False CONFIRMED, unsupported condition of a supported crop | 4.4 % (76/1,720), was 6.2 % | old unsupported set, test half | no (inspected) | **no** (closed-set limit) |
| 7c | False CONFIRMED, unrelated photographs | 0.7 % (4/595), was 1.5 % | test half | no | reduced |
| 8 | RAG answer correctness | **93.3 %** (78.7–98.2); **91.7 %** (64.6–98.5) | H3 (30) ; H5 (12) | **yes**, one run each | **yes** (wide intervals) |
| 8b | RAG retrieval relevance (document recall@1) | 100 % (88.7–100) ; 91.7 % | H3 ; H5 | yes | yes |
| 8c | RAG section selection | 83.3 % ; 66.7 % | H3 ; H5 | yes | **no** |
| 9 | Citation correctness (cited section exists, text verbatim) | **100 %** (49/49 ; 17/17) | H3 ; H5 | yes | **yes** |
| 9b | Missing-information handling | **66.7 %** (8/12; 39–86), was 0/12 | H5 | yes | **no** |
| 10 | Factual correctness of the KB vs external sources | 10 agree, 8 partly, **5 disagree** (of 23 compared); 1 disease unreadable | 27 full pages read, mostly 1–2 per disease | external, no expert | **not established** |
| 11 | Critical workflow success (real browser, real backend) | **100 %**: 31/31 (v3 flow), 59/59 (original app); 31/31 (v1 profile) | headless Edge | — | **yes** (desktop upload, emulated camera; no physical phone) |
| 12 | Concurrent requests, no server error | **66/66 HTTP 200**, 10 models + analyses, 6 workers, 24 s wall, GPU memory 2.9 of 4 GB after the run | live backend | — | **yes** |
| 13 | Test suite pass rate | see S6 | pytest + Vitest | — | see S6 |

## S3. Work completed and verified

1. **Recovery and feature extraction.** The earlier extraction had crashed (CUDA OOM in the loader's pin-memory thread) and left hung processes; they were terminated after verifying their command lines. `sets.py` was restored byte-for-byte from a hash-verified backup (the frozen-code hash matches again); v4 set definitions live in `ml/realworld/v4/sets_v4.py`. Extraction was re-run as **one process, zero loader workers, no pinned memory, atomic saves**: **12 of 12 feature files validated** (row count = set size, 36 logits, finite, feature width; no temp files left).
2. **Unsupported-image safety** → `docs/UNSUPPORTED_IMAGE_SAFETY.md`: the 4.5 % was split into its causes; a new **independent** unsupported-crop set (2,072 photographs, 19 crops, split by crop) was built; two gates (CLIP crop agreement; classifier-embedding similarity to the predicted class's training images) that can only remove CONFIRMED were fitted on development data under a rule declared in advance, replicated on four models, and integrated into **both** endpoints (fail-closed if their assets are missing). τ was not changed.
3. **Weak classes** → `docs/DATASET_QUALITY_REPORT.md` (second pass): gray leaf spot is confused with northern leaf blight (22 of its 28 errors; more confident when wrong), tomato leaf spots are confused with each other and differ by 20–35 points between sources, grape black rot drops from 92 % (development) to 61 % (Portugal); ≈ 1 % of the data are stock photographs / illustrations / infographics; confident disagreements with the label are 2.7 % of the development set, so **label noise cannot explain the gap to 90 %**.
4. **RAG** → `docs/RAG_EVALUATION.md` (second pass): causes of the three H2 failures, **27 source pages read in full (23 of 24 diseases)**, three fresh held-out sets, multi-intent answers, disease-name masking, conservative spelling repair, answerability check.
5. **Real-time input handling:** EXIF orientation fixed (7 orientations + damaged-EXIF tests); resolutions 96–2,400 px, PNG with alpha and WebP return 200; files that are too small / corrupt / wrong type give a clean 400; **served predictions equal evaluated predictions** (60 real photographs: max difference 0.0000, accept/reject 60/60) after the view fix.
6. **Application QA:** original browser suite 59/59; v1-profile analysis suite 31/31; **new v3 suite 31/31** (CONFIRMED disease and healthy with cited passages, UNCERTAIN, both gate vetoes with their explanations, non-plant rejection, history, feedback, mobile layout, single-model ViT v3 from the browser, Models page); a real defect (cited evidence hidden) was found by it and fixed.

## S4. Honest limits and unresolved issues (second pass)

1. **≥ 90 % real-world classification accuracy is not achieved and is not achievable from the data in hand**: the weak classes are weak because of look-alike lesions and source shift, not scarcity or label noise alone. It needs new, expert-labelled photographs from several farms and a **new** sealed set.
2. The sealed set covers 3 of 36 classes and is **consumed**; the development set is not independent. Gate thresholds and the answerability thresholds were fitted on development data.
3. CONFIRMED coverage is **13.6 %** on development photographs (3.2 % on the sealed set before the gates): most real photographs end as UNCERTAIN by design.
4. False CONFIRMED is **not zero**: 0.8 % on unseen unsupported crops (ViT v3; MobileNetV2 v3 2.6 %), 4.4 % on unsupported conditions of supported crops. The gates exist for ViT v3 and MobileNetV2 v3 in serving; the v2+v3 vote policy and the Custom CNN have none.
5. RAG: 12–30 questions per set, wide intervals; section selection 67–83 %; missing-information handling 67 %; the KB is project-authored with no agronomist review; tomato early blight has no readable external source; 5 specific KB claims disagree with a source (recorded, not edited); most diseases rest on 1–2 pages.
6. **No real phone or webcam test**; the camera path was verified only with an emulated device and Vitest. Only headless Edge was used.
7. Vitest timing: the earlier intermittent failure could not be reproduced (7 loaded runs, with and without the change); the 5-second async timeout is a mitigation with no demonstrated effect.
8. The Werkzeug development server is not a production WSGI server; there is no authentication (unchanged).
9. Single seeds; the CNN stays weak (33 %); MobileNetV2 v3 had not converged (first pass).

## S5. Remaining work (cannot be done without new data or an expert)

Collect ≥ 60 expert-labelled photographs per class from ≥ 2 farms for the 33 classes the sealed set could not evaluate, plus unsupported-condition photographs of the 14 crops; build a **new** sealed set; only then retrain / re-fit thresholds. Have an agronomist review the 24 disease documents and the three flagged claims. Test on a real phone camera.

## S6. Test-suite results (final run, 2026-11-16)

| Suite | Result | Notes |
|---|---|---|
| **pytest** (backend + ML, real checkpoints, real knowledge base) | **372 passed, 0 failed** (4 min 19 s) | includes the new gate, EXIF / resolution, serving-view, RAG regression and protocol tests; the frozen-code hash test passes |
| **Vitest** (frontend) | **85 passed, 0 failed** | 83 earlier + 2 for the cited-evidence panel; `vite build` OK |
| Real-browser QA, v3 default flow (`browser_qa_analysis_v3.mjs`) | **31/31** | headless Edge, real backend and checkpoints, 6 real photographs |
| Real-browser QA, original app (`browser_qa.mjs`) | **59/59** | final code |
| Real-browser QA, reviewer features: camera (emulated device), comparison, heat-maps (`browser_qa_features.mjs`) | **58/58** | final code (a first run scored 54/58 because the wrong input photograph was supplied: the check needs an apple cedar-rust leaf; re-run with the correct input) |
| Real-browser QA, image validation (`browser_qa_validation.mjs`, `QA_MODEL=vit`) | **18/18** | final code |
| Concurrency stress (`ml/realworld/v4/stress_test.py`) | **66/66 HTTP 200**, 0 server errors | 10 models + analyses, 6 workers |
| Served vs evaluated predictions (`ml/realworld/v4/serving_parity.py`) | maximum absolute difference 0.0000, accept/reject 60/60 | after the view fix |

**Combined: 457 automated unit / integration tests (372 + 85) and 166 real-browser checks (31 + 59 + 58 + 18) all passing on the final code.** The Vitest timing failure seen once in the first pass did not recur. **Not covered:** a physical phone or webcam, and any browser other than headless Edge.

---

# First pass (2026-11-15) — unchanged below

*Where the second pass above contradicts this text, the second pass is correct: the 4.5 % false-confirmation figure is split into its causes (S1, `docs/UNSUPPORTED_IMAGE_SAFETY.md`); the browser QA that this pass lists as not re-run was re-run (S6); source verification now covers 23 of 24 diseases; the sealed-set and RAG numbers below are unchanged.*

## Plantify — factual accuracy report (accuracy-first pass, 2026-11-15)

Scope: Phases 1–6 of the accuracy-first plan (Phases 7–8, report / PPT / viva, were not touched). Wall-clock used: **≈ 4 h of the 16 h budget** (19:43–23:45 on 2026-11-15; training ran in the background while other phases were worked, so phase times overlap). Nothing was fabricated; every number below is read from a generated report named next to it. All original checkpoints, datasets, the 96 quarantined images, the knowledge base and the legacy app are unchanged (preservation tests pass).

## 1. Bottom line

| Question | Answer |
|---|---|
| Is ≥ 91 % real-world accuracy achieved? | **No, not as a general claim.** The best classifier scores **76.5–79.1 %** on the 2,263-image real-world development set (not independent). On the sealed locked test, **ViT v3 reaches 92.1 % (95 % CI 91.0–93.1) – but only over 3 evaluable classes, all grape** (Esca 89.6 %, healthy 99.1 %, **Black rot 61.1 %**); the other 33 classes could not be evaluated for lack of independent images. |
| Where *is* ≥ 91 % true? | Accuracy **among CONFIRMED** predictions: 95.5 % (92.9–97.2) on development and 97.6 % (91.5–99.3) on the locked set — **but only 16.7 % (development) / 3.2 % (locked) of photographs reach CONFIRMED.** The rest are shown as UNCERTAIN, by design. |
| Was the HTTP 500 fixed? | **Yes.** Root causes found and fixed; 54/54 concurrent requests across 9 models now return 200 (before: 500 on `/api/disease/analyze`, then 54/54 503). |
| RAG ≥ 91 %? | **Not demonstrated.** Held-out (H2, run once): **80 % answer-correct (12/15; CI 55–93)**; document recall@1 93 %; 0 wrong-crop passages; 100 % verbatim citations. |
| Root cause of the gap | Controlled-lab training data vs. field photographs; a handful of classes with no or one field source; source/domain shift (a model trusted on one farm's photographs is far less accurate on another's: 52 % on three never-seen sources for the previous best model); no expert-verified labels. |

## 2. Phase reports

### Audit + HTTP 500 (≈ 0.4 h)
* **Root causes (both reproduced on the real threaded server):** (1) lazy-import race `ImportError: cannot import name 'AutoModel' from 'transformers'` between parallel first requests → HTTP 500; (2) every model stayed on a 4 GB GPU with no eviction and parallel forward passes → CUDA OOM → *every later request 503 until restart*; a failed CLIP load was also cached forever.
* **Fix:** `backend/utils/warmup.py` (single-threaded preload), inference lock + VRAM-budgeted LRU eviction + one OOM retry (`model_registry.py`), serialised, non-permanent CLIP loader (`validation_service.py`), 503 handler. **Files:** `backend/{app,config}.py`, `backend/services/{model_registry,prediction_service,analysis_service,validation_service}.py`, `backend/utils/warmup.py`, `tests/test_runtime_robustness.py` (8 tests).
* **Measured:** 54/54 × 200, 0 server errors, 35 s wall (was 129–286 s); sequential latency 30–570 ms.

### Phase 1 — dataset quality (≈ 0.5 h) → `docs/DATASET_QUALITY_REPORT.md`
95,440 files re-hashed and decoded, **0 unreadable**; no byte-identical image shared by two live roles; 96 quarantined images preserved, none live; controlled images never in a field role. **New defects found:** GVLiD lists identical files under several vineyards (a naive split shared 22 of 28 vineyards between roles; caught by a test before training); CLIP cosine is style-dominated inside one source (a ≥ 0.95 rule would delete most data); 9 near-identical families carry conflicting labels; **PlantCity "corn gray leaf spot" (132 images) judged unverifiable and held out**; GVLiD Esca / Black rot labels are scene-level; controlled photographs are ~7× sharper than field photographs (median over classes). **Out-of-source probe (8,266 never-trained images):** ViT v2 **51.9 %** (50.8–52.9), MobileNetV2 v2 46.9 %, CNN v2 21.7 %; v1 ViT 45.6 % — and v2 fine-tuning *lowered* Portugal accuracy 77 % → 59 % (no Esca photographs).
**Files:** `ml/realworld/v3/{audit_quality,probe_new_sources,embed_new_sources,build_partitions,make_report_quality}.py`, `ml/realworld/data_v3/partitions_v3.csv`, `tests/test_partitions_v3.py` (19 tests).

### Phase 2 — training (≈ 2 h GPU) → `docs/REALWORLD_MODEL_V3_RESULTS.md` §1
ViT-B/16 prioritised (best prior model); MobileNetV2 and CNN trained afterwards because they are cheap (≈ 25 min / 15 min) and keep the three-model comparison like-for-like. Same recipe as v2 on the leakage-checked partition (+2,900 new-source field images, ≤ 30 validated controlled per class, PlantVillage replay); a start-up assertion proves no `val_policy` / `dev_test` / `locked_test` path or hash is in training. ViT v3 over-fitted after epoch 2 (train 89 % vs. val 78 %) — early stopping + `val_model` selection picked epoch 2. One CNN attempt crashed (CUDA OOM, caused by my running extraction at the same time); preserved as `ml/cnn/runs/_failed_attempt1_cnn_rw_v3_cuda_oom_concurrent_extraction` and re-run alone. All originals and v2 checkpoints untouched. **Files:** `ml/realworld/train_v3.py`, `ml/realworld/run_training_v3_small.sh`, new run directories only.

### Phase 3 — real-world prediction (≈ 2 h) → `docs/REALWORLD_MODEL_V3_RESULTS.md` §2–4
* **Why real photographs are harder** (error analysis of the previous best model, dev set): 45 % of errors are *wrong crop* (mostly look-alike healthy classes), 55 % same-crop confusions (early↔late blight…); **110 diseased→healthy errors vs. 46 healthy→diseased** (the unsafe direction); sharper photographs were *less* accurate (source effect, not quality); mean confidence separates correct (0.70) from wrong (0.47).
* **Three states** applied by one shared rule (quality gate → CLIP plant-presence gate → calibrated confidence ≥ τ): CONFIRMED / UNCERTAIN / REJECTED, for the single-model and analysis endpoints. τ and temperature fitted on `val_policy` only, with ≤ 5 % / ≤ 2 % CONFIRMED allowed among unsupported-crop / unrelated development photographs; thresholds were **not** lowered to gain coverage.
* **Development (n = 2,263, not independent):** ViT v2 78.2 % → v3 76.5 % (CI 74.7–78.2); v2+v3 vote 79.1 % (77.4–80.8); MobileNetV2 69.8 → 70.9 %; CNN 30.5 → 33.3 %. v3 did **not** improve the old-source set. CONFIRMED coverage 16.7 % at 95.5 % accuracy; false CONFIRMED on unsupported-crop photographs 4.5 %, unrelated 1.5 %.
* **Locked (sealed, frozen 23:13:36, opened once, each policy evaluated once):** see §1; v2 53.2 % → v3 92.1 % on the 3 evaluable grape classes; the lift is mostly *added field data for classes that had none*, not proof of robustness to new farms (tier V 84.2 %, tier S 93.6 %, tier F 94.4 %).
* **Files:** `ml/realworld/v3/{evaluate_v3,freeze,write_serving_config,make_report_results}.py`, additive edits to `ml/realworld/{sets,extract}.py`, `backend/analysis_config_v3.json`, `backend/field_summary_v3.json`, validation entries (original backed up as `validation_config.pre_v3.json`).

### Phase 4 — RAG (≈ 1.5 h) → `docs/RAG_EVALUATION.md`
74-item (development) + 28-item (H1, development after fixes) + 20-item (H2, held-out) evaluation sets with reference facts and 37 located extension / university source URLs (summaries read, **not** full texts); assistant evaluated separately from classification. **5 retrieval defects found and fixed** (wrong-disease answer for "northern corn leaf blight", wrong-crop answer for "cedar apple rust on tomato", alphabetical document choice, healthy-note answer for undocumented diseases, "manage" returning only one section); each has a regression test (`tests/test_rag_regressions.py`). Result on the unbiased set: **80 % answer-correct**, **0 / 20 wrong-crop passages**, **20 / 20 citations verbatim**, **5 / 5 negative controls**. KB audit: 24/24 disease documents have all 10 fields, 0 numeric dosages, 0 contradictions found among checked claims, 21/24 have an external source, 3 do not; five documented source disagreements. **Files:** `ml/rag/eval/*`, `backend/services/chatbot_service.py`, `backend/kb_sources.json`.

### Phase 5 — disease information and integration (≈ 0.5 h)
Each prediction is bound to its document by exact class identifier (`LABEL_TO_DOC`, all 36 resolve; crop / disease agreement checked by `ml/rag/eval/audit_disease_info.py`). The analysis response now carries `evidence.reference_sources` (authoritative URLs + the notes where sources differ from the knowledge-base wording). CONFIRMED / UNCERTAIN / REJECTED are distinct in the response and UI; UNCERTAIN and REJECTED never receive treatment plans (tested).

### Phase 6 — validation (≈ 0.5 h)
pytest **343 passed** (was 309 at the start of this pass), Vitest **82/83 on the full run + 18/18 in isolation** (one 1-second `findBy` timing flake under CPU load, no frontend code changed), `vite build` OK. Real-checkpoint end-to-end on development images through the Flask app: upload path, all three v3 models, single-model and analysis endpoints, Grad-CAM / attention (`explain=true`), UNCERTAIN, REJECTED (non-plant / unrelated) and the HTTP-500 stress test — **no 5xx**. Predictions come from the loaded checkpoints (hash recorded); no stub outputs. **Not re-run:** the headless-browser QA scripts and a real phone / webcam (the camera path is covered by earlier fake-device browser tests and Vitest only).

## 3. Unresolved issues (complete list)
1. **Locked evidence covers 3 of 36 classes.** 33 classes have no independent field test; closing this needs your own expert-labelled photographs or independent public sources (the locked set is now consumed for these checkpoints).
2. **Grape Black rot recall is 61 %** on held-out vineyards; no overall ≥ 91 % claim is supportable.
3. **CONFIRMED coverage is low** (16.7 % development, 3.2 % locked); most real photographs are UNCERTAIN.
4. **False CONFIRMED on unsupported-crop photographs is 4.5 %** (not zero); the classifier-embedding domain detectors of the original pipeline are not fitted for v3 and are not part of the rule.
5. **Visual-reference retrieval is disabled in the v3 profile** (its index is in the original ViT's embedding space); the evidence-verification panel is hidden. A v3 index needs a rebuild.
6. **Controlled-background (laboratory) leaves are confirmed less often** under v3 (threshold tuned for field photographs).
7. **No class is expert-verified**; PlantCity gray-leaf-spot (132 images) is unverifiable; GVLiD labels are vine-level; 351 flagged and 96 quarantined images were not re-adjudicated.
8. **Classes without field data:** Grape Isariopsis, Peach bacterial spot (0); Tomato target spot (6); spider mites (90, one source).
9. **v3 did not improve the old-source development set**; MobileNetV2 v3 had not converged (best epoch = last); CNN stays weak (33 %); single seeds.
10. **RAG:** unbiased estimate 80 % (CI 55–93) on 15 items; no misspelling tolerance; routing by keywords / GRU; 3 diseases without an external source; source pages read only as search summaries; 0 of 36 KB files carry citations themselves; no agronomist review.
11. Development server (Werkzeug) is not a production WSGI server; no authentication (unchanged).
12. Real device camera test and headless-browser QA not re-run.

## 4. Next action that would actually move the numbers
Collect ≥ 60 expert-labelled photographs per class from ≥ 2 farms for the 33 un-evaluated classes (and re-label PlantCity gray leaf spot), re-partition, retrain, and evaluate once on a *new* locked set; then rebuild the v3 visual index and fit domain detectors for the v3 checkpoints.


## V6 addendum (2026-11-16, night)
Validated calibrated fusion of ViT-B/16 (0.7) and MobileNetV2 (0.3): development accuracy 76.45 % -> 78.17 % (+1.7, paired bootstrap CI 0.8-2.7; fitted on `v3_val_policy` only), CONFIRMED coverage after
gates 14.1 % -> 15.1 %, accuracy among CONFIRMED 97.2 % -> 98.3 %. Development data, not independent; **90 % not reached**. Details and every rejected experiment: `docs/V6_IMPROVEMENT_REPORT.md`.
