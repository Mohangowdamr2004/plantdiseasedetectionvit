# Plantify V6 — improvement report (2026-11-16)

Every number below was measured by a script in this repository (raw files in `ml/reports/v6/`). Development data is **not** an independent test: nothing here is a real-world accuracy claim, and the
**>= 90 % real-world target is NOT reached**. The sealed set was not opened; no checkpoint, dataset, Qdrant collection or knowledge-base text was modified (rollback copies: `backups/pre_v6/`,
`backend/*.pre_v6.json`; hashes: `ml/reports/final_run/preserved_before_final_run.json`).

## A. Real-world accuracy (development set v3_dev_test, n = 2,263, 32 classes)

**Gap diagnosis** (`ml/realworld/v6/posthoc.py` -> `ml/reports/v6/posthoc.json`), ViT-B/16 v3, 533 errors:
wrong crop 262 (49 %; of which healthy-predicted-as-another-crop's-healthy 148), same-crop confusions 271; diseased predicted healthy 115, healthy predicted diseased 43. Crop-level accuracy 88.4 %
(class-level 76.4 %). Source shift is visible (plantwild 73 %, digigreen 53 %, plantpathology2021 80 %). **Label noise is not the explanation:** only 5 of 2,263 photographs (0.2 %) are ones where
both models are >= 95 % confident in the same class that differs from the label. Calibration is good overall (ECE 0.029 ViT, 0.027 MobileNetV2) but uneven by crop (ECE 0.16-0.18 for corn and peach).
Image-quality terciles (sharpness, brightness, resolution, CLIP plant/leaf probability) explain little; the largest single error is look-alike healthy classes of different crops.

**Controlled experiments** (all fitted on `v3_val_policy` only; paired bootstrap on dev_test; adoption rule fixed in advance: >= +1.5 points, CI excluding 0, macro-F1 not lower, stable under 12 re-fits):

| Method | dev_test accuracy | difference vs ViT alone (95 % CI) | adopted |
|---|---|---|---|
| ViT-B/16 v3 alone (served before V6) | 76.45 % | — | — |
| Class-prior (logit) adjustment | 76.45 % | 0.0 | no (no effect) |
| CLIP zero-shot crop prior | 77.42 % | +1.0 (0.5 – 1.5) | no (< 1.5) |
| **Calibrated log-linear fusion ViT 0.7 + MobileNetV2 0.3** | **78.17 %** | **+1.7 (0.8 – 2.7)** | **YES** |
| kNN blend on ViT embeddings | 77.95 % | +1.5 (0.5 – 2.6) | no (more machinery; see policy below) |
| fusion + prior + kNN | 79.28 % | +2.8 (1.8 – 3.9) | no (coverage falls to 11.8 %) |
| MobileNetV2 alone + crop prior / class prior | 69.9 % / 70.9 % (baseline 70.9 %) | −1.0 (−2.2 – 0.2) / 0 | no |
| Per-crop temperature (fused) | ECE 0.0207 vs 0.0241 global | accuracy among confirmed fell | no |

**Training experiments** (carry over from `docs/FINAL_RUN_EXPERIMENTS.md`, plus seeds): MobileNetV2 control seeds 42 / 1 / 2: 71.06 / 71.06 / 71.41 % (seed spread ≈ ±0.2); ViT control seeds 42 / 1:
78.30 / 77.24 % on dev_test but 76.56 / 76.74 % on val_policy (baseline 77.18 %): the ViT "gain" does not hold on the second development set, so **no new checkpoint was adopted**.

**Adopted: the validated fusion**, served by `/api/disease/analyze` (config `fusion` block; `tests/test_v6_fusion.py` proves serving equals the experiment). Accuracy **and coverage measured together**
(threshold re-fitted with the original rule: precision >= 0.95 on val_policy, <= 5 % / 2 % CONFIRMED among unsupported / unrelated development photographs; gates unchanged):

| | ViT alone (before) | Fusion (V6) |
|---|---|---|
| accuracy / macro-F1 | 76.45 % / 74.7 | **78.17 % / 75.5** |
| CONFIRMED coverage (after both safety gates) | 14.1 % | **15.1 %** |
| accuracy among CONFIRMED | 97.2 % | **98.3 %** |
| false CONFIRMED, independent unsupported crops (n = 962) | 1.04 % | **0.83 %** |
| false CONFIRMED, unsupported conditions (n = 2,556) / unrelated photos (n = 595) | 3.44 % / 0.67 % | 3.09 % / 0.67 % |

Not lowered: the confirmation threshold is **higher** than before in accuracy terms (0.9514 on the fused score, re-fitted, not hand-lowered). Everything remains development evidence.

## B/C. Prediction reliability and image-quality intelligence
* Eight-state safety system unchanged; the fused rule is evaluated with the same gates. Browser QA exercises both gate vetoes with photographs re-picked for the fused rule
  (`ml/realworld/v6/pick_qa_images_v6.py`; the old ViT-only picks no longer reach the threshold).
* New `POST /api/image/quality` (no model, ~10 ms) and `quality_advice` in every predict / analyze response. Three levels: **blocking** (only the three already-validated checks: resolution, blur,
  darkness), **warning** (a signal with a *measured* accuracy gap) and **tip** (no claimed effect). `ml/realworld/v6/quality_validation.py` tested 14 candidate signals: **only two validated**
  (very high sharpness / grain: accuracy 63 % vs 79 %, n = 77; low CLIP plant probability, already rejected by the plant gate). Glare (flagged photos were *more* accurate), darkness, low contrast,
  busy backgrounds, small leaf area and "several subjects" were **not** found to reduce accuracy, so they never block and are shown only as general tips. Multiple-leaf detection is **not
  technically supported** (only a hint).
* The Detect page checks the chosen photo before analysing and explains what is wrong and how to fix it; staged progress text is announced to screen readers.

## D. RAG
Fresh question sets were written **before** each change and run once (H6 development after tuning; **H8, H9 unbiased on first run**):

| Set (first run) | unsupported-topic refused: pre-V6 -> V6 | multi-intent both sections | ordinary questions answered |
|---|---|---|---|
| H7 | 5/12 -> 6/12 (keyword list only; led to the semantic detector) | 3/4 -> 4/4 | 9/10 -> 10/10 |
| **H8** | **9/12 -> 12/12** | 2/4 -> 3/4 | 6/10 -> 6/10 |
| **H9** | **5/8 -> 6/8** | 3/4 -> 3/4 | 5/10 -> 6/10 |

* **Fixed:** the market-price question and its relatives (prices, costs, losses, prevalence, forecasts, legal status, brands, citations) are refused, by a keyword list **plus** a semantic detector (masked
  question vs prototypes, fitted with zero false refusals on 196 development in-scope questions). No invented figure, dosage, prevalence or citation is ever produced; a citation request lists only
  the pages recorded in `backend/kb_sources.json` as provenance.
* **Added:** evidence rank and `evidence_id` per cited passage, recorded external sources per passage, "source conflict" notes for the five disagreements, follow-up questions (every generated
  follow-up is tested to be answered from the same document), conservative router additions.
* **Rejected after measurement:** an embedding-based intent fallback improved one fresh set by 1 item but cut H3 28 -> 24 and H5 11 -> 7; it was removed.
* **Still open (measured):** ordinary paraphrased questions are answered correctly only about 60 % of the time on fresh sets (wrong-section retrieval and lexical over-refusal), unchanged from before.
  Earlier held-out sets are unchanged (H3 28/30, H4 11/13, H5 11/12; missing-information refusals H5 11/15).
* **Knowledge-base disagreements:** the five are recorded with sources in `backend/kb_proposed_corrections.json` (status `proposed_not_applied`, `agronomist_approved: false`); the KB text, Qdrant and
  `kb_sources.json` are unchanged. The assistant shows a conflict note next to the cited passage.

## E/F/G. Explanations, comparison, UX
* Analysis returns one map per main model for the decided class (ViT attention rollout, MobileNetV2 Grad-CAM; never fused) with a "what this map can and cannot tell you" note.
* The comparison table shows each model's prediction, confidence, agreement, its own single-model rule, and a summary that states agreement or disagreement, both predicted classes, the fused
  confidence against its threshold and that the evidence is development data. The primary model stays labelled.
* Accessibility / mobile: status regions are `aria-live`, visible focus outlines, reduced-motion support, tables scroll horizontally on phones. Not tested on a physical phone.

## H. Tests (final code, compared with the pre-V6 baseline)
| Suite | pre-V6 | V6 |
|---|---|---|
| pytest | 381 passed | **412 passed** (+3 fusion parity, +28 quality / RAG) |
| Vitest | 86 | **93 passed**, no unhandled errors (a mock defect from the previous run was fixed) |
| Vite build | OK | OK |
| Browser: v3 flow / original / reviewer features / validation | 31 / 59 / 58 / 18 | **34 / 59 / 58 / 18 = 169** |
| Repeated inference | 15/15 identical | 15/15 per model; fused analysis 5/5 identical (0.35 s; 0.6 s with two maps) |
| Concurrency (36 mixed requests, 4 workers) | 36 x 200 | 36 x 200, 0 x 5xx |
Tests changed and why: the v3 browser suite got 3 new checks and re-picked veto photographs; an existing Vitest mock was corrected; no assertion was relaxed to pass.

## Resources
Training peaked at 1,281 MiB (MobileNetV2) / 1,797 MiB (ViT) VRAM; free system RAM fell to 0.1-0.5 GB (the machine is at its limit; one GPU job at a time; the training pre-flight had to be
lowered to 0.5 GB with one data worker). `start_plantify.bat` is unchanged and verified.

## Unresolved limitations
Real-world accuracy remains ~78 % (development), far from 90 %; the fusion gain is +1.7 points. More photographs from new farms with expert labels and a **new sealed set** are required
(`ml/realworld/expert_collection/`). Look-alike healthy classes of different crops are the largest error source. Paraphrase handling in the assistant is weak. The five KB disagreements are
unresolved and no agronomist reviewed anything. No physical phone / webcam test. KCC data was never available; the RNN stays synthetic-trained.
