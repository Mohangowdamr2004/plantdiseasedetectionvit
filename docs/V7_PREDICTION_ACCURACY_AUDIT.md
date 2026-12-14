# V7 prediction accuracy audit

*Master pass, 2026-11-17. This is an **investigation**: no model, checkpoint, threshold, fusion weight, tier or class mapping was changed (hashes verified, §9). Where a number below is mine it is reproduced by `ml/reports/v7/master/verify_accuracy.py` from the stored confusion matrices; where it is older it is cited to its report.*

## 1. Which number means what

| Evidence | Set | n | Status | Headline |
|---|---|---|---|---|
| Laboratory test split | PlantVillage-style, plain background (`ml/data/manifest.csv`, split = test) | 9,645 | held-out (same distribution as training) | ViT-B/16 99.78 %, MobileNetV2 99.73 % — says almost nothing about field photographs |
| **Development set (served system)** | `v3_dev_test`, real photographs of PlantWild / PlantSeg / PlantPathology 2021 / PlantDoc / DigiGreen, 32 of 36 classes present | 2,263 | **development — NOT independent** (it influenced weights, τ and the tier cut-off) | fused **80.25 %**, ViT alone 76.45 %, MobileNetV2 70.88 % |
| Never seen in training | DigiGreen + PlantDoc official test | 289 | not trained on, but the same collections informed policy choices; small n | fused 70.9 % (CI 65.5–75.9), ViT alone 70.6 % |
| Earlier baseline (page "Models") | 4 field collections, **laboratory-trained ViT only, 15 Nov** | 5,175 | independent *for that old model*; **not the served system** | 36.71 % (CI 35.4–38.0) |
| Sealed grape-only set | 3 of 36 classes (grape) | ≥ 30 per class | consumed once, 15 Nov, earlier ViT alone | 92.1 % — **never** Plantify's overall accuracy |
| **Independent real-world test of the current system** | — | — | **does not exist** | — |

**No claim of 90 % real-world accuracy is supported by any of the above.** The honest statement is: about 80 % on a development set of real photographs, about 71 % on two collections never trained on, ~98 % among the ~16 % of photographs that are confirmed (development).

## 2. Independent verification of the development figures

`ml/reports/v7/master/verify_accuracy.py` recomputes every metric from the raw confusion matrices (`ml/reports/v7/eval/confusion_*.csv`):

| System | n | Accuracy | Wilson 95 % CI | Macro P / R / F1 (32 classes with photographs) | Weighted F1 | Crop-level accuracy |
|---|---|---|---|---|---|---|
| ViT-B/16 (served view) | 2,263 | 76.45 % | 74.7–78.1 | 74.7 / 77.1 / 74.7 | 76.6 | 88.4 % |
| MobileNetV2 | 2,263 | 70.88 % | 69.0–72.7 | 67.6 / 69.1 / 67.4 | 71.4 | 82.4 % |
| Fusion, V6 views | 2,263 | 78.17 % | 76.4–79.8 | 75.6 / 77.4 / 75.5 | 78.3 | 89.5 % |
| **Fusion, served (crop views)** | 2,263 | **80.25 %** | 78.6–81.8 | 77.6 / 79.1 / 77.5 | 80.4 | 91.0 % |

All match `docs/V7_ACCURACY_REPORT.md` and the config (`fusion.measured_development.accuracy_fusion = 0.8025`). The report's "80.3 %" is the same number rounded to one decimal; the UI shows 80.25 %.

## 3. Per-class findings (served fusion; full table in `V7_ACCURACY_REPORT.md` § 3)

* Classes with **no development photograph** (cannot be evaluated at all): Grape Esca, Grape leaf blight (Isariopsis), Peach bacterial spot, Tomato spider mites. Two more have fewer than 20 (Strawberry leaf scorch 17, Tomato target spot 1). **Six of 36 classes have no reliable real-photograph evidence**; the app can still predict them.
* Weakest classes with ≥ 20 photographs (F1): Corn gray leaf spot 45 % (recall 35 %), Tomato early blight 50 % (recall 41 %), Tomato bacterial spot 53 %, Tomato Septoria 55 %, Cherry healthy 58 % (precision 43 %), Potato early blight 61 %.
* Largest single confusion: Apple healthy → Cherry healthy, 59 photographs (2.6 points of total accuracy), almost all from PlantPathology 2021 (domain, not label noise).
* About half of ViT's errors are a **wrong crop** (262 of 533), mostly look-alike healthy leaves.
* Per-source fused accuracy: DigiGreen 51.7 % (n = 87), PlantWild 75.8 %, PlantDoc test 79.2 %, PlantSeg 83.9 %, PlantPathology 87.2 %, PlantDoc train 87.5 % (n = 24).

## 4. Calibration and confidence

* Global ECE 0.028 (fusion) — but very uneven by crop: Cherry 0.30, Apple 0.17, Soybean 0.13 (V7 report § 4). The temperature scaling is global per model.
* **Three different "confidence" values exist and the UI conflated them** (fixed in this pass, §5): *raw* softmax, *calibrated* (temperature-scaled) and *fused calibrated*. A model's own confidence rule (ViT ≥ 0.9648, MobileNetV2 ≥ 0.9364) is evaluated on the **calibrated** score. Live example (confirmed strawberry photograph): ViT raw 94.3 %, calibrated 98.7 %, rule threshold 96.5 % → "met" is correct; the table showed only the raw 94.3 % beside "≥ 96.5 % met", which read as a contradiction. The same photograph: MobileNetV2 raw 93.7 %, calibrated 96.8 % (rule 93.6 %), fused 98.4 %.
* Confidence is not accuracy: among *Probable* photographs (fused 50 %–94.8 %, both models agree) 88.1 % are correct; among *Uncertain* 68.4 %.

## 5. Display / terminology defects found and corrected (no model behaviour changed)

| # | Defect | Root cause | Fix |
|---|---|---|---|
| 1 | "ViT 94.8 % but own rule ≥ 96.5 % met" | table showed `confidence` (raw) while `own_confidence_rule.met` is computed on `calibrated_confidence` (`analysis_service.py` `own_rule(key, cal.max())`) | table now shows **Raw score** and **Calibrated score** and the column "Own confidence rule (on the calibrated score)" |
| 2 | 98.6 % called "the primary model's score" in one place and "fused confidence" in another | the notions panel text and the uncertain panel still said "primary model" although the decision is the fused score (`candidate.model == "fusion"`) | header says "Fused confidence"; notions panel and uncertain panel say fused; "Agrees with primary?" → "Agrees with the fused decision?" |
| 3 | Column "Held-out test accuracy" for 76.5 % / 70.9 % | those figures are the **development** set (the backend even says "not independent"), the field name `held_out_test_accuracy` is a legacy API name | column header derived from the backend's own `split` text → **"Development-set accuracy (not independent)"**, with n and set name in each cell. The API field name is unchanged (contract) |
| 4 | Models page showed a 36.7 % "external evaluation" as if current | file `ml/reports/field/external_eval.json` is dated 15 Nov and measured the laboratory-trained ViT (`policy.primary_model: "vit"`) | section relabelled **earlier baseline**, with date and model named; a new "Current system on real-world photographs" card (from the config that makes the decisions, via the new read-only `GET /api/model/current-evaluation`) is shown first |
| 5 | Laboratory 99.7 % shown on the Models page | correct but unlabelled as lab | headings now "Laboratory test-split metrics"; banner states it is not field accuracy and not the accuracy of the current system |
| 6 | Staged progress ticks advancing on a 2.5 s timer | implied completed steps that were not measured | replaced by real elapsed seconds and a plain list; no ticks, no percentage |
| 7 | `accuracy_context.distinguish` called the real-world models' set a "held-out laboratory test set" | stale wording | corrected |

Not changed: the historical 92.1 % grape-only sentence remains in its own dashed "Historical result" box (earlier corrected); it is never shown as overall accuracy.

## 6. Pipeline inspection

* **Data and splits.** Lab data: 64,199 images, 0 unreadable, grouped split by original photograph, 0 groups across splits, 18 exact-duplicate groups all inside one split (`docs/DATASETS.md`, re-run 2026-11-14). Real-world v3 partition is leakage-checked (partition hash recorded in the config). Class imbalance 3.49× in the lab set; in the field data imbalance does **not** explain recall differences (Spearman ρ = 0.028, p = 0.88).
* **Domain shift** is the dominant cause: 99.8 % laboratory vs 80 % real. Mendeley archives were audited and rejected (64 % already in the training set; no field photographs).
* **Preprocessing** is identical in training and serving (parity tests); serving averages whole photograph + two centre crops (85 %, 70 %) + mirror images per model.
* **Thresholds / tiers**: τ = 0.9481 re-fitted by the V6 rule; tiers fixed in V7; confirmed = quality gate + plant gate + fused ≥ τ + two veto-only safety gates.
* **Unsupported-image handling**: 0.62 % of 962 unsupported-crop photographs falsely confirmed; the dedicated detector (AUC 0.84) was not adopted. Unsupported crops cannot be reliably detected.
* **Label quality**: not audited class by class; the largest confusions were traced to collection style, not wrong labels. A manual audit of the weakest classes is proposed (`V7_MODEL_IMPROVEMENT_REPORT.md`).
* **Leakage risks remaining**: τ, fusion weights and the tier cut-off were fitted on development data; the 80.25 % therefore carries mild optimism that cannot be measured without a new independent set.

## 7. Inference time (measured)

| Item | Value | Source |
|---|---|---|
| ViT-B/16 single forward pass | 29 ms GPU / 440 ms CPU | `ml/reports/model_comparison.json` |
| MobileNetV2 single forward pass | 8.7 ms GPU / 30.6 ms CPU | same |
| Full analysis, warm, no maps (5 images × 4 runs) | **258–314 ms server-side** (270–450 ms wall) | `ml/reports/v7/master/analyze_probe_after.json` |
| First analysis after a restart (lazy model load) | **14.7 s** server-side | same |

Each analysis runs 6 forward passes per model (whole photograph and two crops, each with its mirror image) plus CLIP and the gates.

## 8. Verdicts

| Area | Verdict |
|---|---|
| Fusion is genuinely better than ViT alone | **Yes on the development set**: +3.8 points over ViT alone (80.25 % vs 76.45 %; paired-bootstrap 95 % CI of the difference +2.6 to +5.0, from `analysis_config_v3.json`); **not demonstrable** on the 289 never-seen photographs (+0.3, one photograph, CI −3.5 to +4.2) |
| Confidence ordering is useful | Yes: confirmed 98.4 %, probable 88.1 %, uncertain 68.4 % correct (development) |
| 90 % real-world accuracy | **Not supported** |
| Training / validation leakage in the lab data | None found (grouped split, hash audit) |

## 9. Protection check

`backups/pre_v7_master/HASHES.sha256.txt` was taken before any change; the served checkpoints (`ml/vit/runs/vit_b16_rw_v3/best/model.safetensors`, `ml/mobilenet/runs/mnv2_rw_v3/best.pt`) and `backend/analysis_config_v3.json`, `backend/model_registry.json` are verified unchanged in `V7_FINAL_TEST_RESULTS.md`.
