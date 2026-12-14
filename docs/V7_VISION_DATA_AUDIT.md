# Vision evaluation — data availability audit

**Verdict: INSUFFICIENT DATA** — 0 candidate independent photographs; 200 are the minimum before any comparison may be interpreted (and the expert protocol asks for 2160).

## Why each existing photograph group cannot be used

| Group (role in partitions_v3.csv) | Photographs | Eligible | Reason |
|---|---|---|---|
| controlled_train | 9971 | 0 | laboratory-style training photographs |
| train | 8591 | 0 | training photographs |
| excluded_excluded | 3202 | 0 | excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label |
| locked_test | 2555 | 0 | the sealed real-world set; opened once on 2026-11-15 and CONSUMED: it may not be reused for any evaluation |
| dev_test | 2263 | 0 | development test set: it influenced decisions (documented as NOT untouched) |
| val_policy | 1135 | 0 | used to select models, calibration or thresholds (development) |
| excluded_family_overflow | 679 | 0 | excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label |
| val_model | 645 | 0 | used to select models, calibration or thresholds (development) |
| excluded_exact_duplicate_across_roles | 599 | 0 | excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label |
| excluded_near_duplicate_of_field | 469 | 0 | excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label |
| excluded_near_duplicate_across_roles | 457 | 0 | excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label |
| excluded_controlled_copy | 319 | 0 | excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label |
| excluded_label_unverified_review | 132 | 0 | excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label |
| excluded_uncertain_provenance | 126 | 0 | excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label |
| excluded_label_conflict | 85 | 0 | excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label |
| excluded_near_duplicate_of_plantvillage | 10 | 0 | excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label |
| excluded_near_duplicate_of_eval | 3 | 0 | excluded from training because it is a duplicate / near-duplicate of a development image, or its label is unverified or in conflict: leakage or no verified label |
| unsupported-crop set (data_v4) | 2072 | 0 | public-dataset photographs of crops Plantify does not cover, used to develop and check the unsupported-crop gate; labels are the datasets' own, not expert-verified for this purpose |

## The only possible source: the expert-labelled collection

`ml/realworld/expert_collection/` holds **0 manifest rows and 0 image files** (0/36 classes have any photograph). It needs ≥ 60 photographs per class from ≥ 2 farms (≥ 2160 in total), each approved by a named expert, and `python -m ml.realworld.expert_collection.validate_collection` must print READY.

Nothing was fabricated to fill it, and the sealed set was not touched. See `docs/V7_VISION_DATASET_PLAN.md` for how to collect and label the data.
