# Real-world dataset v3: partition rules and revised distributions (Stage E) - DRAFT

**Status: draft. No v3 partition has been written, no model has been trained.** Numbers below are measured counts of the corrected data and of the validated Mendeley images; proposals are marked.

## 1. Domains

| Domain | Contents | May be used for |
|---|---|---|
| `field_or_web_unverified` | existing PlantDoc / PlantWild / PlantSeg / Plant Pathology / DigiGreen images that are not verified PlantVillage copies | train, validation (development test only) |
| `field_new_verified` | PlantCity, Portugal, GVLiD (+ later sources) after ingestion and the duplicate funnel | train, validation, locked test by allocation |
| `field_collected` | your photographs | train / validation / locked test by site |
| `controlled_background` | MP_dataset (PlantVillage), validated Mendeley A images | capped training component; controlled-domain evaluation only |
| `controlled_copy`, `uncertain_provenance` | Stage A removals | none (quarantine) |

## 2. Partition rules

1. Duplicate families (CLIP >= 0.98 transitive + ORB-verified copies + identical source page / plant id) are assigned as a whole to one partition; pair protection at 0.95 across partitions as before; at most 3 images per family in training; one per family in validation / test.
2. Source-aware: whole vineyards / farms / datasets can be allocated to validation or locked test; the locked set follows `docs/REALWORLD_LOCKED_TEST_SET.md`.
3. Roles: `train`, `val_model` (early stopping), `val_policy` (temperatures, calibration, verification thresholds), `dev_test` (the corrected 2,263 images: development comparisons only), `locked_test` (sealed).
4. Pre-generated augmented copies are never counted as photographs; augmentation happens during training. Controlled images are capped (proposal: at most the number of field images of the class in the batch sampler, so that they cannot dominate) and their domain is a logged column.

## 3. Revised distributions available today (before new-source ingestion)

| Class | field train | field val | dev test | **+ Mendeley controlled (eligible)** | MP_dataset train (controlled) | + new downloaded source images (not yet ingested) |
|---|---|---|---|---|---|---|
| Apple___Cedar_apple_rust | 312 | 68 | 269 | 13 | 612 | - |
| Apple___healthy | 272 | 84 | 466 | 157 | 1405 | plantcity: 206 |
| Blueberry___healthy | 209 | 64 | 60 | 169 | 1270 | - |
| Cherry_(including_sour)___Powdery_mildew | 77 | 18 | 24 | 13 | 1177 | - |
| Cherry_(including_sour)___healthy | 173 | 51 | 55 | 51 | 1278 | plantcity: 125 |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 149 | 34 | 40 | 23 | 1148 | plantcity: 132 |
| Corn_(maize)___Common_rust_ | 190 | 37 | 67 | 44 | 1335 | - |
| Corn_(maize)___Northern_Leaf_Blight | 227 | 52 | 56 | 42 | 1335 | - |
| Corn_(maize)___healthy | 80 | 24 | 38 | 33 | 1301 | plantcity: 142 |
| Grape___Black_rot | 208 | 46 | 67 | 43 | 1321 | gvlid: 808 |
| Grape___Esca_(Black_Measles) | 0 | 0 | 0 | 102 | 1344 | portugal: 1000, gvlid: 888 |
| Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | 0 | 0 | 0 | 44 | 1204 | - |
| Grape___healthy | 152 | 42 | 43 | 10 | 1184 | plantcity: 372, portugal: 1122, gvlid: 1109 |
| Orange___Haunglongbing_(Citrus_greening) | 191 | 35 | 64 | 2335 | 1406 | - |
| Peach___Bacterial_spot | 0 | 0 | 0 | 399 | 1286 | - |
| Peach___healthy | 144 | 47 | 37 | 12 | 1208 | - |
| Pepper,_bell___Bacterial_spot | 136 | 38 | 42 | 54 | 1339 | - |
| Pepper,_bell___healthy | 187 | 50 | 50 | 146 | 1391 | - |
| Potato___Early_blight | 176 | 40 | 59 | 70 | 1357 | - |
| Potato___Late_blight | 203 | 49 | 62 | 84 | 1357 | - |
| Potato___healthy | 146 | 44 | 71 | 1 | 1270 | - |
| Raspberry___healthy | 158 | 41 | 35 | 18 | 1246 | - |
| Soybean___healthy | 166 | 51 | 49 | 2304 | 1414 | - |
| Squash___Powdery_mildew | 314 | 63 | 80 | 268 | 1214 | - |
| Strawberry___Leaf_scorch | 54 | 11 | 17 | 13 | 1242 | - |
| Strawberry___healthy | 146 | 43 | 40 | 11 | 1276 | - |
| Tomato___Bacterial_spot | 236 | 55 | 56 | 335 | 1190 | plantcity: 400 |
| Tomato___Early_blight | 237 | 50 | 75 | 67 | 1344 | plantcity: 400 |
| Tomato___Late_blight | 268 | 55 | 76 | 185 | 1295 | plantcity: 294 |
| Tomato___Leaf_Mold | 215 | 44 | 59 | 79 | 1316 | plantcity: 400 |
| Tomato___Septoria_leaf_spot | 200 | 45 | 50 | 192 | 1221 | plantcity: 341 |
| Tomato___Spider_mites Two-spotted_spider_mite | 2 | 0 | 0 | 307 | 1218 | plantcity: 127 |
| Tomato___Target_Spot | 6 | 2 | 1 | 247 | 1279 | - |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 157 | 37 | 51 | 1730 | 1372 | - |
| Tomato___Tomato_mosaic_virus | 153 | 37 | 47 | 136 | 404 | - |
| Tomato___healthy | 147 | 43 | 57 | 237 | 1348 | plantcity: 400 |

Totals: field train 5,691; field val 1,400; dev test 2,263; Mendeley controlled eligible 9,974; MP_dataset train 44,907.

## 4. Leakage checks that must pass before any v3 training

* no path or SHA-256 in more than one role; no ORB-verified copy across roles; no locked-source image or family in any training / validation / calibration / index file; Mendeley images assigned family-wise and absent from PlantVillage validation / test families; domain column present for every row; class names equal `ml/data/class_mapping.json` (36); the Stage A corrected file is the base. These checks will be implemented as tests (`tests/test_realworld_v3.py`) together with the partition builder.

