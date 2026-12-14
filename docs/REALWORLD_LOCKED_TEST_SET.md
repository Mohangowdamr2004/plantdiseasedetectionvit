# Locked real-world test set: strategy (Stage D) - NOT BUILT YET

**Status: the locked test set does not exist.** No image has been allocated to it and no model has been evaluated on one. Building it requires (a) your approval of the source allocation below and (b) the photographs you collect for the classes that have only one public source. The 2,345-image test set (`ml/realworld/data/splits.csv`, now 2,263 after the Stage A correction) influenced development and **must not be described as untouched**; it remains a *development* test set.

## 1. Rules (binding once the set exists)

1. **Source-separated.** A locked unit is a whole source (dataset / country / farm / vineyard / photographer / plant). No image of a locked source - and no duplicate family of one - may appear in training, validation, calibration, threshold selection, the RAG reference index, or retrieval-benchmark development.
2. **Field domain only.** `domain = field_or_web_verified` or `field_collected`. Controlled-background images (PlantVillage-style, Mendeley) and verified PlantVillage copies are excluded.
3. **Labels**: only `expert_verified` or `source_label` (the source's own diagnosis); `review` photographs are held out and not scored.
4. **One image per duplicate family; all photographs of one plant together.**
5. **Access control**: stored under `ml/realworld/locked_test/` with a manifest of SHA-256 hashes; a single evaluation script refuses to run unless a `frozen.json` exists that records the hashes of all checkpoints, thresholds, calibration and configuration files; every access is appended to an access log; the set is evaluated **once**. A test (`tests/`) checks that no training / tuning script references the directory and that no locked path or hash occurs in any training partition.
6. **Minimum support**: a class gets a reported accuracy only with at least 30 independent locked images (preferably >= 60 from >= 2 sources); otherwise it is reported as 'not evaluated'.
7. **No claim of 90 %** unless the locked evaluation shows it with its confidence interval, per model, for RAG and for the complete pipeline separately.

## 2. Proposed source allocation (needs your approval)

| Class | Locked test (proposal) | Training / validation (proposal) | Why |
|---|---|---|---|
| Grape Esca | Portugal vineyards (`Esca Complex` 1000) + your photographs | GVLiD (888) split by vineyard; Italy / France if downloaded | country-level separation |
| Grape healthy | Portugal `Healthy` (1122) | GVLiD (1109) by vineyard, PlantCity (372), existing | same |
| Grape black rot | a held-out set of GVLiD vineyards (vineyard-, not country-separated: weaker) + your photographs | existing PlantSeg / PlantWild + remaining GVLiD vineyards | only one new source |
| Tomato bacterial spot, early / late blight, Septoria, leaf mold, healthy | Bangladesh set after per-image label verification + your photographs | PlantCity (400, 400, 294, 341, 400, 400 images), existing | PlantCity (Pakistan) is the largest source and is needed for training the weak classes |
| Tomato spider mites, target spot, mosaic virus | **your photographs only** | PlantCity spider mites 127 (train / val by group); existing | one public source or none: no source-separated public test is possible |
| Peach bacterial spot, Grape Isariopsis | **your photographs only** (pathologist-labelled) | none yet | no verified public source |
| Strawberry leaf scorch | your photographs + (if verified) a Roboflow set | existing 54 + 11 | tiny |
| All other classes | whichever new field source is verified (corn: China set lead; orange: leads) and your photographs | existing sources | as available |

Until the photographs exist, **the classes with a CRITICAL gap cannot have a locked test, and nothing may be claimed for them.**

## 3. Build procedure (after approval)

1. Ingest the allocated locked sources into `ml/realworld/locked_test/` (>= 768 px side kept, no resizing below 512), manifest with source / licence / label status.
2. Duplicate funnel (CLIP + ORB) against *every* existing image (PlantVillage, Mendeley A, all real-world partitions): remove duplicates **from the training side** and record the removals; the locked side keeps one image per family.
3. Label verification step for `review_required` classes (you or an agronomist) before inclusion.
4. Freeze: write `locked_manifest.csv` hashes, publish the support table (images per class and source), then seal.
5. Evaluate each model, RAG and the full pipeline once, after Stage G is frozen. Report with Wilson intervals; report classes below the support minimum as not evaluated.

