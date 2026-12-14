# V7 model improvement report (proposals — nothing here was implemented)

*Master pass, 2026-11-17. Per the project rules, any change to model weights, thresholds, fusion weights, tiers, class mapping or the dataset **stops at a proposal until you approve it**. Evidence is in `V7_PREDICTION_ACCURACY_AUDIT.md`. No served behaviour changed in this pass except an output-neutral speed-up (`V7_REALTIME_PERFORMANCE_REPORT.md`).*

## 1. Implemented in this pass (low risk, output-neutral, measured)

| Change | Baseline → new | Evidence |
|---|---|---|
| Evidence retrieval batched + cached | 188 ms → 89 ms (cold class) → ~0 ms (repeat); outputs identical | `ml/reports/v7/master/rag_stage_timing.json`, before/after probes, `tests/test_v7_master_perf.py` |
| Display corrections (raw vs calibrated score, fused vs primary wording, development-set naming, stale baseline label) | prediction values unchanged | `V7_PREDICTION_ACCURACY_AUDIT.md` § 5 |

Controlled comparison for the speed-up: same code path, same 5 photographs, same process; fused confidence difference 0.0 on every photograph, evidence passages identical, similarity difference ≤ 1e-7.

## 2. Proposals, ranked by expected value

Each lists: problem · why it should help · files · cost · how success is measured · what could go wrong.

### P1 — A new independent test set (highest value; no model change)
* **Problem**: the headline 80.25 % is a development figure; there is no independent real-world test of the served system. The sealed set is consumed and covered 3 grape classes only.
* **Why**: it is the only way to make a defensible real-world claim, and it would show how optimistic the development figure is (τ, fusion weights and tier cut-off were fitted on development data).
* **Files**: new set under `ml/realworld/expert_collection/` (no code change).
* **Cost**: your time — photographs of ≥ 30 leaves for as many of the 14 crops as possible, labelled by someone who can name the disease, ideally from ≥ 2 farms or gardens; ~10 minutes of compute to evaluate.
* **Success**: accuracy with Wilson CI overall and for the 36 classes (reporting only those with ≥ 30 images), confirmed-subset accuracy and coverage, false confirmations on non-supported plants.
* **Risk**: it can only report a lower number than 80 %; that is the point.

### P2 — Label audit of the weakest classes (cheap, no training)
* **Problem**: Tomato early blight (recall 41 %), Corn gray leaf spot (35 %), Tomato bacterial spot, Septoria. Their confusion partners are visually close classes; field-collection labels may be noisy.
* **Why**: if a sample of misclassified photographs turns out mislabelled, the "error" is not the model's.
* **Files**: none (a review sheet generated from `ml/reports/v7/eval/confusion_fusion.csv` and the dev partition).
* **Cost**: ~1–2 hours manual review of ~100 photographs.
* **Success**: share of reviewed errors that are label errors, with a CI. **Risk**: reviewer is not an agronomist; ambiguity remains.

### P3 — More Apple field photographs (retraining; needs approval)
* **Problem**: 59 Apple-healthy photographs predicted Cherry-healthy (2.6 points of total accuracy), almost all from PlantPathology 2021 (only 21 training photographs of that style exist).
* **Why**: it is the single largest error cell, and the cause is style coverage, not class imbalance.
* **Files**: `ml/realworld/v3/*` training scripts, a new checkpoint (the current ones stay untouched).
* **Cost**: a fine-tune of ViT-B/16 and MobileNetV2 on the 4 GB GPU, several hours; new data needs a licence check.
* **Success**: Apple-healthy recall and total accuracy on **a fresh held-out set** (not the current development set), plus no loss on other crops (per-class table). **Risk**: gain on development data without real gain (the V7 E5 retrain gave +1–2 points where the rule needed +3 and was rejected); regression on Cherry.

### P4 — More test-time views (served behaviour change; needs approval)
* **Problem/why**: the two centre-crop views added +2.1 points (E3). Further scales may add a little.
* **Files**: `backend/analysis_config_v3.json` (`fusion.crop_views`), `ml/realworld/v7/tta_views.py`, parity tests.
* **Cost**: +2 forward passes per model per view ≈ +40–60 ms warm per extra view on this GPU (estimated from 6 passes ≈ 260 ms; **not measured**). τ would have to be re-fitted by the same V6 rule.
* **Success**: development accuracy gain whose paired 95 % CI excludes 0, **and** no loss on the 289 never-seen photographs. **Risk**: more tuning on the same development set = more optimism. Recommended only after P1.

### P5 — Per-crop calibration (previously rejected; not recommended)
Lowered ECE but lowered accuracy among confirmed results in V6 and was rejected by the pre-written rule; not revisited.

### P6 — Class-weighted loss (not recommended)
Imbalance does not explain recall differences (Spearman ρ = 0.028), so the expected benefit is small for a retraining cost.

### P7 — Unsupported-crop detector (already tried)
AUC 0.84, 30 % detection at 3.4 % false flags; adoption rule not met (E4). Unsupported plants therefore cannot be reliably rejected; this stays a stated limitation.

### P8 — Fit fusion weights on never-seen collections (not recommended)
n = 289: any fit would be noise.

## 3. What I would do first
P1 (independent set) → P2 (label audit) → only then P3/P4 with the new set as the judge. Until P1 exists, keep quoting: **~80 % development, ~71 % on two never-seen collections, ~98 % among the ~16 % confirmed; 90 % not reached.**
