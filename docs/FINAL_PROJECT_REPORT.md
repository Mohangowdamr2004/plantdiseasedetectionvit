# Plantify — final project report

*Plant disease recognition with calibrated, evidence-grounded decision support. Status as of 2026-11-16. The measured results are in `docs/ACCURACY_REPORT.md`; where this report and that file differ, that file is correct. Deadline 2026-11-18.*

## 1. Abstract

Plantify classifies a leaf photograph into one of **36 crop/condition classes over 14 crops** with three trained models (ViT-B/16, MobileNetV2, a custom CNN) and decides whether the result may be shown as a diagnosis. Laboratory accuracy is high (99.07 % / 98.15 % / 96.25 % on PlantVillage), but real field photographs are far harder: the original models score 43 % / 20 % / 12 % on them. Fine-tuning on leakage-checked field data lifts the best single model (ViT v3) to **76.5 %** and the best ensemble to **79.1 %** on a development set of 2,263 photographs (not independent), with macro-F1 0.75 / 0.77. **The 90 % target for general real-world accuracy was not reached and is not claimed.** The system therefore never presents a result as certain: a three-state policy (CONFIRMED / UNCERTAIN / REJECTED) combines image-quality and plant-presence checks, temperature-calibrated confidence and two unsupported-image safety gates; 97.4 % of CONFIRMED development results are correct, but only 13.6 % of photographs reach CONFIRMED. Treatment and prevention text comes from a project-authored, citation-bearing knowledge base through retrieval that returns verbatim, cited sections (answer correctness 93.3 % and 91.7 % on two held-out question sets; citations 100 %). Limits, in order of importance: no independent field evaluation for 33 of 36 classes; no expert review of the knowledge base (5 of its claims disagree with an external page); false confirmation reduced but not zero.

## 2. Objectives

1. Recognise 36 classes from a phone or desktop photograph.
2. Be honest about uncertainty: confirm only what is reliable, and say why otherwise.
3. Explain: model comparison, Grad-CAM / attention maps, cited knowledge-base evidence.
4. Answer plant-health questions without inventing facts or dosages.
5. Evaluate honestly: separate laboratory, development and independent results, report per-class figures and intervals, and never tune on the sealed test set.

## 3. Architecture

```
React (Vite) ── /api ──> Flask backend (single process, threaded)
   Detect / Camera / Models / Assistant / History / About
                          │
        upload ──> decode (format, size, EXIF orientation) ──> quality checks (resolution, sharpness, brightness)
                          ├─ CLIP ViT-B/32 (zero-shot, never fine-tuned): plant presence + image embedding
                          ├─ ViT-B/16 v3 (primary) / MobileNetV2 v3 / custom CNN v3 (+ v1, v2 kept)  — one inference lock, GPU-budgeted LRU model cache
                          ├─ temperature scaling → calibrated confidence
                          ├─ safety gates: CLIP crop agreement + similarity to training embeddings of the predicted class
                          ├─ three-state decision (CONFIRMED / UNCERTAIN / REJECTED)  — identical rule for both endpoints
                          ├─ Grad-CAM (CNNs) / attention rollout (ViT) on request
                          └─ knowledge base (36 documents) → Qdrant (embedded, local) with bge-small-en-v1.5 text embeddings → cited passages
   Assistant: keyword + GRU intent → entity scoping (crop / disease) → TF-IDF retrieval → verbatim sections; answerability check; spelling repair
   History (SQLite), feedback (stored as PENDING, never ground truth), image-quality guidance
```

Two endpoints share one decision rule: `/api/disease/predict` (one model, the user picks) and `/api/disease/analyze` (three models, evidence-checked). A model that cannot load its safety assets accepts nothing (fail-closed).

## 4. Data and leakage control

* **Laboratory:** PlantVillage (train/val/test) and a Mendeley two-dataset collection; copies and conflicts audited; 96 images of uncertain provenance quarantined and kept.
* **Field:** PlantDoc, PlantWild, PlantSeg, PlantPathology-2021, DigiGreen, PlantCity, GVLiD vineyards, Portuguese vineyards. 95,440 files re-hashed and decoded (0 unreadable).
* **Leakage controls:** SHA-256 duplicates; CLIP near-duplicate families (≥ 0.98, same source/vineyard) kept inside one role; whole vineyards in one role; cross-role near-duplicates dropped; controlled images never used as field images; an unverifiable label group (PlantCity "corn gray leaf spot", 132 images) held out. Tests read the real partition file.
* **Roles:** train / validation (model selection) / validation (policy) / development test (2,263, influenced earlier development, **not independent**) / **sealed test** (2,555, 3 evaluable classes, opened once) / a separate independent unsupported-crop set (2,072 images, 19 crops, split by crop).
* **Known data defects (documented, not hidden):** ≈ 1 % stock photographs / figures; label noise in web data (confident disagreements = 2.7 % of the development set); no expert-verified labels.

## 5. Methods

* **Fine-tuning recipe:** AdamW, cosine schedule, label smoothing 0.1, square-root inverse-frequency sampling, class-weighted loss, real-world augmentation, fp32 (GTX 1650, 4 GB), early stopping on field validation macro-F1; training set 8,591 field images + ≤ 30 validated controlled images per class + PlantVillage replay. Original checkpoints and v2 are untouched.
* **Calibration and policy:** temperature scaling on the policy validation split; τ = smallest confidence with ≥ 95 % precision there and ≤ 5 % / 2 % false acceptance on unsupported / unrelated development photographs.
* **Unsupported-image gates:** (A) probability that CLIP puts on the predicted crop among 14 supported and 58 other plants; (B) mean cosine similarity of the classifier's embedding to its 5 nearest training embeddings of the predicted class. Fitted on development data under a rule declared beforehand (minimise false CONFIRMED subject to keeping ≥ 85 % of correct confirmed images); they can only remove CONFIRMED.
* **RAG:** retrieval returns whole knowledge-base sections verbatim with file and section; for one named disease two matching intents return both sections; conservative spelling repair (edit distance, domain words only); an answerability check (lexical coverage AND bge similarity) refuses questions whose facts the KB lacks.

## 6. Results (measured; see `docs/ACCURACY_REPORT.md` for every target)

| | Result | Data | Independent |
|---|---|---|---|
| Laboratory accuracy (ViT / MobileNetV2 / CNN) | 99.07 / 98.15 / 96.25 % | PlantVillage test | yes, but laboratory |
| Real-world accuracy, ViT v3 | **76.5 %** (74.7–78.2); macro-F1 0.746 | development, 2,263 | no |
| Real-world accuracy, ViT v2+v3 vote | 79.1 % (77.4–80.8); macro-F1 0.765 | development | no |
| MobileNetV2 v3 / CNN v3 | 70.9 % / 33.3 % | development | no |
| Sealed set, ViT v3 | 92.1 % over 3 grape classes; Black rot recall 61.1 % | locked, 2,440 images | yes, once |
| Accuracy among CONFIRMED / coverage | 97.4 % / 13.6 % | development | no |
| False CONFIRMED, unseen unsupported crops | 2.2 % → 0.8 % | 962 photographs | yes |
| False CONFIRMED, unsupported conditions of supported crops | 6.2 % → 4.4 % | 1,720 photographs | no |
| RAG answer correctness | 93.3 % (n = 30), 91.7 % (n = 12) | held-out, one run each | yes |
| Citation correctness | 100 % (49/49, 17/17) | same | yes |
| Missing-information handling | 8/12 (was 0/12) | held-out | yes |

**Why the real-world number is low** (diagnosed, not guessed): look-alike lesions (gray leaf spot vs northern leaf blight; tomato early blight / Septoria / bacterial spot), source shift (recall differs by 20–35 points between sources for the same class), inconsistent labels in web data, and no field data for several classes. Class imbalance and label noise are minor causes.

## 7. Verification of the application

* **Tests:** pytest on real checkpoints and real knowledge base; Vitest (85); real-browser QA over the DevTools protocol (v3 flow 31/31, original 59/59, v1 profile 31/31); concurrency stress 66/66 HTTP 200; served-versus-evaluated parity exact on 60 real photographs. Counts of the final run: `docs/ACCURACY_REPORT.md` S6.
* **Defects found by this verification and fixed:** single-model serving view mismatch; EXIF orientation; hidden cited evidence; over-refusing and under-refusing in the assistant; the earlier HTTP 500 (import race, GPU out-of-memory).

## 8. Limitations

1. General real-world accuracy < 90 %; 33 of 36 classes have no independent field test.
2. The sealed set is consumed; every threshold and gate was fitted on development data.
3. Most real photographs end UNCERTAIN; false confirmation is not zero (0.8 % unseen crops; 4.4 % unsupported conditions, which a closed-set classifier cannot avoid).
4. The knowledge base is unreviewed by an agronomist; 5 claims disagree with a source; tomato early blight has no readable source and most diseases rest on 1–2 pages.
5. No physical phone/webcam test; headless Edge only; development server, no authentication.
6. Single seeds; custom CNN weak; assistant section selection 67–83 %.

## 9. Future work

New expert-labelled photographs (≥ 60 per class, ≥ 2 farms) → new sealed set → cleaned retraining → re-fitted thresholds and gates; classes for the unsupported conditions that dominate false confirmation; an agronomist review of the knowledge base; multi-seed training; production WSGI server with authentication; real-device camera testing.

## 10. Reproducibility

`docs/ACCURACY_REPORT.md` lists the commands; every report is generated by a script from the JSON files in `ml/reports/`. Launch commands are in `PROJECT_STATUS.md` section 15.


## 11. Final run addendum (2026-11-16, evening)

* **Architecture:** the main workflow is **two** models — ViT-B/16 (primary) and MobileNetV2 (secondary); the Custom CNN is preserved and archived (`/api/models?all=1`). The decision rule
  is unchanged. See `docs/ARCHITECTURE.md` §5e.
* **One-command start:** `start_plantify.bat` (backend + frontend + proxy check + browser, `stop_plantify.bat` to stop). Verified: fresh start, reuse of a running dev server, refusal when a foreign
  program holds port 5000, clean stop, request from the frontend origin reaching the API.
* **Accuracy work:** 8 controlled experiments (6 MobileNetV2, 2 ViT) — **no demonstrated improvement; the 90 % target remains unreached** (best development 76.4–78.3 %, ViT). `docs/FINAL_RUN_EXPERIMENTS.md`.
* **RAG:** verified per model (216/216 grounded, scoped, verbatim-cited answers each); one real defect found and fixed (inflected question words refused); the five knowledge-base disagreements were
  re-investigated (`docs/KB_DISAGREEMENT_INVESTIGATION.md`) — knowledge base unchanged, no agronomist review.
* **Tests:** pytest, Vitest and four real-browser suites pass on the final code (`docs/TESTING_REPORT.md` §9). Hardware (webcam / phone) tests are **pending** (`docs/MANUAL_HARDWARE_TEST_CHECKLIST.md`).
* **Still open:** ≥ 90 % real-world accuracy (needs new expert-labelled photographs and a new sealed set), KCC data (the RNN is trained on a synthetic corpus), agronomist review, authentication / deployment.
