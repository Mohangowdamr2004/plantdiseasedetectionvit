# Image validation and out-of-distribution (OOD) handling — measured results (auto-generated)

_Generated 2026-11-14 22:52 by `python -m ml.ood.make_validation_report` from `ml/reports/ood/*.json`. Re-run the evaluation scripts instead of editing by hand._

## 1. Evaluation collections

All collections are **separate from PlantVillage** and were never used for training any classifier. Every unrelated image has a deterministic **dev** or **test** half (hash of its path): the dev half was used only to choose methods / operating points, the test half only for the numbers in §5. Sources, licenses and image indices are in `ml/ood/collection/manifest.csv`.

| Category | Source | Dev | Test |
|---|---|---|---|
| flowers | Oxford Flowers-102 (`nkirschi/oxford-flowers`) | 97 | 103 |
| animals | Oxford-IIIT Pets (`enterprise-explorers/oxford-pets`) — cats, dogs | 106 | 94 |
| humans | CelebA face portraits (`huggan/CelebA-faces-with-attributes`) — **faces only** | 99 | 101 |
| buildings | Europe landmarks (`SablikJan/europe-landmarks-classification`) | 101 | 99 |
| ground_soil | Natural ground textures (`texturedesign/td01_natural-ground-textures`), 512 px crops — soil/gravel/sand, not necessarily agricultural soil | 99 | 101 |
| unfamiliar_leaves | Leaves of crops outside the 14 supported: blackgram and Aegle marmelos / hog plum / lemon (`Project-AgML/*`, cc-by-4.0) | 102 | 97 |

Plus **236 in-the-wild photographs of supported crops** (PlantDoc test split, `agyaatcoder/PlantDoc`, cc-by-4.0) used only as a field-photo probe, and the 4 non-PlantVillage photographs of supported crops found inside `MP_dataset/`.

## 2. Plant presence (pretrained zero-shot CLIP ViT-B/32)

OpenAI CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, revision `3d74acf9…`), used **zero-shot** with fixed prompts written before any result was seen (`ml/ood/plant_presence.py`). It was not trained or modified here. Limitations: prompt-dependent, biased by web data, can be fooled, says nothing about *which* crop.

* `plant_prob` threshold = 0.9650 — rule: highest validation retention (99/98/95/90 %) with ≤ 5 % false acceptance on the *dev* half of animals/humans/buildings/ground. Selected retention **99%** (dev FAR 0.7%; meets target: True).
* PlantVillage test images passing the plant check: 99.2% (9564/9645; CI 99.0–99.3%).

| Unrelated category (test half) | flagged NON-PLANT | looks leaf-like |
|---|---|---|
| flowers | 4.9% (5/103; CI 2.1–10.9%) | 0.0% (0/103; CI 0.0–3.6%) |
| animals | 100.0% (94/94; CI 96.1–100.0%) | 0.0% (0/94; CI 0.0–3.9%) |
| humans | 100.0% (101/101; CI 96.3–100.0%) | 0.0% (0/101; CI 0.0–3.7%) |
| buildings | 100.0% (99/99; CI 96.3–100.0%) | 0.0% (0/99; CI 0.0–3.7%) |
| ground_soil | 96.0% (97/101; CI 90.3–98.5%) | 0.0% (0/101; CI 0.0–3.7%) |
| unfamiliar_leaves | 1.0% (1/97; CI 0.2–5.6%) | 97.9% (95/97; CI 92.8–99.4%) |

Field photographs (supported crops) passing the plant check: 95.3% (225/236; CI 91.8–97.4%); judged leaf-like: 91.5% (216/236; CI 87.3–94.5%). AUROC plant vs non-plant (test): 0.9997.

## 3. Calibration (temperature scaling fitted on the validation split)

| Model | T | test ECE raw → calibrated | test NLL raw → calibrated | field-photo accuracy | field mean confidence raw / calibrated |
|---|---|---|---|---|---|
| ViT-B/16 | 0.568 | 0.0996 → 0.0008 | 0.1131 → 0.0120 | 37.2% (n=226) | 0.57 / 0.79 |
| MobileNetV2 | 0.542 | 0.0928 → 0.0011 | 0.1066 → 0.0125 | 28.3% (n=226) | 0.51 / 0.78 |
| Custom CNN | 0.542 | 0.0798 → 0.0017 | 0.0956 → 0.0147 | 18.6% (n=226) | 0.49 / 0.76 |
| Legacy ViT (third-party reference) | 0.967 | 0.0006 → 0.0004 | 0.0055 → 0.0054 | 38.1% (n=226) | 0.73 / 0.74 |

Calibration fixes the in-distribution scores (ECE falls to ≈0) but **does not transfer to photographs that look different**: on field photographs the calibrated mean confidence stays far above the actual accuracy. A calibrated probability is still not an OOD detector.

## 4. OOD method selection (development half) and final operating point

Methods: softmax confidence (MSP, the baseline), max-logit, energy, **Mahalanobis distance** in the classifier's embedding (shrinkage ∈ {0.001, 0.01, 0.1}), **class-prototype cosine similarity**. Selection rule: highest AUROC of validation-ID vs OOD-dev. Operating point rule: highest ID retention in {99, 98, 95, 90 %} such that pooled dev false acceptance ≤ 5 %.

| Model | selected | dev AUROC | retention | test AUROC (ID test vs OOD test) | PlantVillage test kept | unrelated test accepted |
|---|---|---|---|---|---|---|
| ViT-B/16 | maha@0.001 | 0.9998 | 99% (meets: True) | 0.9998 | 98.8% (9529/9645; CI 98.6–99.0%) | 0.3% (2/595; CI 0.1–1.2%) |
| MobileNetV2 | maha@0.1 | 0.9976 | 98% (meets: True) | 0.9987 | 98.3% (9477/9645; CI 98.0–98.5%) | 1.5% (9/595; CI 0.8–2.9%) |
| Custom CNN | cosine | 0.9946 | 95% (meets: True) | 0.9953 | 95.1% (9172/9645; CI 94.7–95.5%) | 1.2% (7/595; CI 0.6–2.4%) |
| Legacy ViT (third-party reference) | maha@0.001 | 1.0000 | 99% (meets: True) | 1.0000 | 99.1% (9553/9645; CI 98.8–99.2%) | 0.0% (0/595; CI 0.0–0.6%) |

Every method at its own rule-based operating point (test half) — shows why softmax confidence alone is not enough:

| Model | method | retention | meets dev target | test AUROC | PlantVillage test kept | unrelated test accepted (FAR) |
|---|---|---|---|---|---|---|
| ViT-B/16 | msp | 99% | True | 0.9968 | 99.0% | 1.3% |
| ViT-B/16 | msp_calibrated | 99% | True | 0.9971 | 99.0% | 1.5% |
| ViT-B/16 | max_logit | 99% | True | 0.9958 | 99.1% | 1.0% |
| ViT-B/16 | energy | 99% | True | 0.9957 | 99.1% | 1.0% |
| ViT-B/16 | maha@0.001 | 99% | True | 0.9998 | 98.8% | 0.3% |
| ViT-B/16 | maha@0.01 | 99% | True | 0.9998 | 98.8% | 0.3% |
| ViT-B/16 | maha@0.1 | 99% | True | 0.9998 | 98.8% | 0.3% |
| ViT-B/16 | cosine | 99% | True | 0.9994 | 98.9% | 1.3% |
| MobileNetV2 | msp | 98% | True | 0.9876 | 98.0% | 4.9% |
| MobileNetV2 | msp_calibrated | 98% | True | 0.9884 | 98.1% | 5.7% |
| MobileNetV2 | max_logit | 98% | True | 0.9963 | 98.0% | 2.5% |
| MobileNetV2 | energy | 98% | True | 0.9962 | 98.1% | 2.5% |
| MobileNetV2 | maha@0.001 | 98% | True | 0.9986 | 98.3% | 1.3% |
| MobileNetV2 | maha@0.01 | 98% | True | 0.9986 | 98.3% | 1.3% |
| MobileNetV2 | maha@0.1 | 98% | True | 0.9987 | 98.3% | 1.5% |
| MobileNetV2 | cosine | 95% | True | 0.9965 | 95.0% | 1.5% |
| Custom CNN | msp | 90% | True | 0.9625 | 90.0% | 5.0% |
| Custom CNN | msp_calibrated | 90% | True | 0.9663 | 90.1% | 4.9% |
| Custom CNN | max_logit | 90% | True | 0.9717 | 90.3% | 4.7% |
| Custom CNN | energy | 90% | True | 0.9725 | 90.3% | 4.7% |
| Custom CNN | maha@0.001 | 95% | True | 0.9946 | 95.5% | 2.2% |
| Custom CNN | maha@0.01 | 95% | True | 0.9946 | 95.6% | 2.2% |
| Custom CNN | maha@0.1 | 95% | True | 0.9944 | 95.4% | 2.0% |
| Custom CNN | cosine | 95% | True | 0.9953 | 95.1% | 1.2% |
| Legacy ViT (third-party reference) | msp | 99% | True | 0.9999 | 99.1% | 0.2% |
| Legacy ViT (third-party reference) | msp_calibrated | 99% | True | 0.9999 | 99.1% | 0.2% |
| Legacy ViT (third-party reference) | max_logit | 99% | True | 1.0000 | 99.2% | 0.0% |
| Legacy ViT (third-party reference) | energy | 99% | True | 1.0000 | 99.2% | 0.0% |
| Legacy ViT (third-party reference) | maha@0.001 | 99% | True | 1.0000 | 99.0% | 0.0% |
| Legacy ViT (third-party reference) | maha@0.01 | 99% | True | 1.0000 | 99.0% | 0.0% |
| Legacy ViT (third-party reference) | maha@0.1 | 99% | True | 1.0000 | 99.0% | 0.0% |
| Legacy ViT (third-party reference) | cosine | 99% | True | 1.0000 | 99.1% | 0.0% |

## 5. Quality thresholds (controlled degradation experiments, validation images)

612 validation images; baseline mean accuracy of the three classifiers 99.3%; tolerance 2 percentage points.

| Down-scaled to (px) | 16 | 24 | 32 | 48 | 64 | 96 | 128 | 160 | 192 | 224 |
|---|---|---|---|---|---|---|---|---|---|---|
| mean accuracy | 23.6% | 42.4% | 56.9% | 78.9% | 87.7% | 97.8% | 98.9% | 99.2% | 99.3% | 99.3% |

| Gaussian blur σ (px) | 0.5 | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| mean accuracy | 99.3% | 97.9% | 83.7% | 63.9% | 45.8% | 29.2% | 19.8% |

**Derived thresholds:** minimum shorter side = **96 px** (smallest tested side from which accuracy stays within tolerance); damaging blur starts at σ = **2**; minimum sharpness = **33.60** (Youden-optimal separation of damaging blur from clean images: TPR 99.8%, FPR on clean 0.0%).

How often these thresholds would flag the other collections (transparency — sharpness depends on content, so it can mis-flag good photographs from other sources):

| Collection | n | low resolution | blurry |
|---|---|---|---|
| flowers | 200 | 0.0% | 0.0% |
| animals | 200 | 0.0% | 0.0% |
| humans | 200 | 0.0% | 0.0% |
| buildings | 200 | 0.0% | 0.0% |
| ground_soil | 200 | 0.0% | 0.0% |
| unfamiliar_leaves | 199 | 0.0% | 0.0% |
| plantdoc_field | 236 | 0.8% | 0.0% |

## 6. End-to-end pipeline (the exact `decide` rules of the backend) — test halves only

False rejection = a supported PlantVillage test leaf that does not end in an accepted state. False acceptance = an unrelated image that **does** end in an accepted state (a confirmed diagnosis would be shown). UNCERTAIN_PREDICTION counts as not accepted. Intervals: Wilson 95 %.

| Model | false rejection (supported leaves, PlantVillage test) | false acceptance (all unrelated) | false acceptance (non-leaf categories only) | field photos accepted |
|---|---|---|---|---|
| ViT-B/16 | 2.6% (254/9645; CI 2.3–3.0%) | 0.3% (2/595; CI 0.1–1.2%) | 0.0% (0/498; CI 0.0–0.8%) | 8.9% (21/236; CI 5.9–13.2%) |
| MobileNetV2 | 3.1% (302/9645; CI 2.8–3.5%) | 0.8% (5/595; CI 0.4–1.9%) | 1.0% (5/498; CI 0.4–2.3%) | 8.1% (19/236; CI 5.2–12.2%) |
| Custom CNN | 5.7% (552/9645; CI 5.3–6.2%) | 0.7% (4/595; CI 0.3–1.7%) | 0.8% (4/498; CI 0.3–2.1%) | 7.2% (17/236; CI 4.5–11.2%) |
| Legacy ViT (third-party reference) | 2.5% (240/9645; CI 2.2–2.8%) | 0.0% (0/595; CI 0.0–0.6%) | 0.0% (0/498; CI 0.0–0.8%) | 1.7% (4/236; CI 0.7–4.3%) |

### False acceptance by category (unrelated test half)

| Model | flowers | animals | humans | buildings | ground_soil | unfamiliar_leaves |
|---|---|---|---|---|---|---|
| ViT-B/16 | 0/103 | 0/94 | 0/101 | 0/99 | 0/101 | 2/97 |
| MobileNetV2 | 5/103 | 0/94 | 0/101 | 0/99 | 0/101 | 0/97 |
| Custom CNN | 4/103 | 0/94 | 0/101 | 0/99 | 0/101 | 0/97 |
| Legacy ViT (third-party reference) | 0/103 | 0/94 | 0/101 | 0/99 | 0/101 | 0/97 |

### How the unrelated test images were classified (state counts)

**ViT-B/16**

| Category | NON_PLANT_IMAGE | OUT_OF_DISTRIBUTION | UNSUPPORTED_CROP | LOW_QUALITY_IMAGE | UNCERTAIN_PREDICTION | accepted (SUPPORTED/HEALTHY) |
|---|---|---|---|---|---|---|
| flowers | 5 | 98 | 0 | 0 | 0 | 0 |
| animals | 94 | 0 | 0 | 0 | 0 | 0 |
| humans | 101 | 0 | 0 | 0 | 0 | 0 |
| buildings | 99 | 0 | 0 | 0 | 0 | 0 |
| ground_soil | 97 | 4 | 0 | 0 | 0 | 0 |
| unfamiliar_leaves | 1 | 1 | 93 | 0 | 0 | 2 |

**MobileNetV2**

| Category | NON_PLANT_IMAGE | OUT_OF_DISTRIBUTION | UNSUPPORTED_CROP | LOW_QUALITY_IMAGE | UNCERTAIN_PREDICTION | accepted (SUPPORTED/HEALTHY) |
|---|---|---|---|---|---|---|
| flowers | 5 | 93 | 0 | 0 | 0 | 5 |
| animals | 94 | 0 | 0 | 0 | 0 | 0 |
| humans | 101 | 0 | 0 | 0 | 0 | 0 |
| buildings | 99 | 0 | 0 | 0 | 0 | 0 |
| ground_soil | 97 | 4 | 0 | 0 | 0 | 0 |
| unfamiliar_leaves | 1 | 1 | 95 | 0 | 0 | 0 |

**Custom CNN**

| Category | NON_PLANT_IMAGE | OUT_OF_DISTRIBUTION | UNSUPPORTED_CROP | LOW_QUALITY_IMAGE | UNCERTAIN_PREDICTION | accepted (SUPPORTED/HEALTHY) |
|---|---|---|---|---|---|---|
| flowers | 5 | 94 | 0 | 0 | 0 | 4 |
| animals | 94 | 0 | 0 | 0 | 0 | 0 |
| humans | 101 | 0 | 0 | 0 | 0 | 0 |
| buildings | 99 | 0 | 0 | 0 | 0 | 0 |
| ground_soil | 97 | 4 | 0 | 0 | 0 | 0 |
| unfamiliar_leaves | 1 | 1 | 95 | 0 | 0 | 0 |

**Legacy ViT (third-party reference)**

| Category | NON_PLANT_IMAGE | OUT_OF_DISTRIBUTION | UNSUPPORTED_CROP | LOW_QUALITY_IMAGE | UNCERTAIN_PREDICTION | accepted (SUPPORTED/HEALTHY) |
|---|---|---|---|---|---|---|
| flowers | 5 | 98 | 0 | 0 | 0 | 0 |
| animals | 94 | 0 | 0 | 0 | 0 | 0 |
| humans | 101 | 0 | 0 | 0 | 0 | 0 |
| buildings | 99 | 0 | 0 | 0 | 0 | 0 |
| ground_soil | 97 | 4 | 0 | 0 | 0 | 0 |
| unfamiliar_leaves | 1 | 1 | 95 | 0 | 0 | 0 |

### Supported leaves: states and accuracy

| Model | PlantVillage test states | accuracy (all) | accuracy (accepted only) | false rejection healthy classes | false rejection diseased classes |
|---|---|---|---|---|---|
| ViT-B/16 | SUPPORTED_PREDICTION 6100, HEALTHY_PREDICTION 3291, LOW_QUALITY_IMAGE 10, NON_PLANT_IMAGE 80, UNSUPPORTED_CROP 110, UNCERTAIN_PREDICTION 54 | 99.78% | 99.94% | 1.8% (60/3350; CI 1.4–2.3%) | 3.1% (194/6295; CI 2.7–3.5%) |
| MobileNetV2 | SUPPORTED_PREDICTION 6057, HEALTHY_PREDICTION 3286, LOW_QUALITY_IMAGE 10, NON_PLANT_IMAGE 80, UNSUPPORTED_CROP 161, UNCERTAIN_PREDICTION 51 | 99.73% | 99.94% | 1.9% (65/3350; CI 1.5–2.5%) | 3.8% (237/6295; CI 3.3–4.3%) |
| Custom CNN | SUPPORTED_PREDICTION 5869, HEALTHY_PREDICTION 3224, LOW_QUALITY_IMAGE 10, NON_PLANT_IMAGE 80, UNSUPPORTED_CROP 454, OUT_OF_DISTRIBUTION 4, UNCERTAIN_PREDICTION 4 | 99.62% | 99.93% | 3.8% (127/3350; CI 3.2–4.5%) | 6.8% (425/6295; CI 6.2–7.4%) |
| Legacy ViT (third-party reference) | SUPPORTED_PREDICTION 6097, HEALTHY_PREDICTION 3308, LOW_QUALITY_IMAGE 10, NON_PLANT_IMAGE 80, UNSUPPORTED_CROP 89, OUT_OF_DISTRIBUTION 1, UNCERTAIN_PREDICTION 60 | 99.94% | 99.96% | 1.3% (43/3350; CI 0.9–1.7%) | 3.1% (197/6295; CI 2.7–3.6%) |

### In-the-wild photographs of supported crops (PlantDoc) — what the validation does with them

| Model | accepted | classifier accuracy, all mapped (cross-dataset class matching) | accuracy when accepted | accuracy when not accepted |
|---|---|---|---|---|
| ViT-B/16 | 8.9% (21/236; CI 5.9–13.2%) | 37.2% (84/226; CI 31.1–43.6%) | 61.9% (13/21; CI 40.9–79.2%) | 34.6% (71/205; CI 28.5–41.4%) |
| MobileNetV2 | 8.1% (19/236; CI 5.2–12.2%) | 28.3% (64/226; CI 22.8–34.5%) | 57.9% (11/19; CI 36.3–76.9%) | 25.6% (53/207; CI 20.1–32.0%) |
| Custom CNN | 7.2% (17/236; CI 4.5–11.2%) | 18.6% (42/226; CI 14.1–24.2%) | 47.1% (8/17; CI 26.2–69.0%) | 16.3% (34/209; CI 11.9–21.9%) |
| Legacy ViT (third-party reference) | 1.7% (4/236; CI 0.7–4.3%) | 38.0% (86/226; CI 32.0–44.5%) | 50.0% (2/4; CI 15.0–85.0%) | 37.8% (84/222; CI 31.7–44.4%) |

These are real-world photographs of crops the system supports. Most are **not** accepted, and the classifiers' accuracy on them is far below the PlantVillage figures: PlantVillage-trained models do not generalise to field photographs, and the validation correctly declines most of them. The price is a high rejection rate for genuine field photos.

### Degraded supported leaves — ViT-B/16

| degradation | n | LOW_QUALITY_IMAGE | still accepted as a diagnosis |
|---|---|---|---|
| blur_sigma_1 (mild: should still be accepted) | 300 | 6.7% (20/300; CI 4.4–10.1%) | 87.7% (263/300; CI 83.5–90.9%) |
| blur_sigma_2 | 300 | 99.7% (299/300; CI 98.1–99.9%) | 0.0% (0/300; CI 0.0–1.3%) |
| blur_sigma_4 | 300 | 100.0% (300/300; CI 98.7–100.0%) | 0.0% (0/300; CI 0.0–1.3%) |
| downscaled_128px (mild: should still be accepted) | 300 | 4.7% (14/300; CI 2.8–7.7%) | 91.0% (273/300; CI 87.2–93.7%) |
| downscaled_48px | 300 | 100.0% (300/300; CI 98.7–100.0%) | 0.0% (0/300; CI 0.0–1.3%) |
| downscaled_24px | 300 | 100.0% (300/300; CI 98.7–100.0%) | 0.0% (0/300; CI 0.0–1.3%) |

### Degraded supported leaves — MobileNetV2

| degradation | n | LOW_QUALITY_IMAGE | still accepted as a diagnosis |
|---|---|---|---|
| blur_sigma_1 (mild: should still be accepted) | 300 | 6.7% (20/300; CI 4.4–10.1%) | 71.3% (214/300; CI 66.0–76.2%) |
| blur_sigma_2 | 300 | 99.7% (299/300; CI 98.1–99.9%) | 0.0% (0/300; CI 0.0–1.3%) |
| blur_sigma_4 | 300 | 100.0% (300/300; CI 98.7–100.0%) | 0.0% (0/300; CI 0.0–1.3%) |
| downscaled_128px (mild: should still be accepted) | 300 | 4.7% (14/300; CI 2.8–7.7%) | 77.3% (232/300; CI 72.3–81.7%) |
| downscaled_48px | 300 | 100.0% (300/300; CI 98.7–100.0%) | 0.0% (0/300; CI 0.0–1.3%) |
| downscaled_24px | 300 | 100.0% (300/300; CI 98.7–100.0%) | 0.0% (0/300; CI 0.0–1.3%) |

### Degraded supported leaves — Custom CNN

| degradation | n | LOW_QUALITY_IMAGE | still accepted as a diagnosis |
|---|---|---|---|
| blur_sigma_1 (mild: should still be accepted) | 300 | 6.7% (20/300; CI 4.4–10.1%) | 77.7% (233/300; CI 72.6–82.0%) |
| blur_sigma_2 | 300 | 99.7% (299/300; CI 98.1–99.9%) | 0.0% (0/300; CI 0.0–1.3%) |
| blur_sigma_4 | 300 | 100.0% (300/300; CI 98.7–100.0%) | 0.0% (0/300; CI 0.0–1.3%) |
| downscaled_128px (mild: should still be accepted) | 300 | 4.7% (14/300; CI 2.8–7.7%) | 88.3% (265/300; CI 84.2–91.5%) |
| downscaled_48px | 300 | 100.0% (300/300; CI 98.7–100.0%) | 0.0% (0/300; CI 0.0–1.3%) |
| downscaled_24px | 300 | 100.0% (300/300; CI 98.7–100.0%) | 0.0% (0/300; CI 0.0–1.3%) |

## 7. Uncertainty (temperature-scaled confidence) — is the decision rule useful?

Threshold rule: 1st percentile of the calibrated top-1 probability among *correctly classified validation images*. Error-detection AUROC compares possible scores on the validation split.

| Model | threshold | test images kept | test errors flagged | accuracy kept vs all (test) | field: accuracy kept vs all | error-detection AUROC (val): MSP raw / calibrated / margin |
|---|---|---|---|---|---|---|
| ViT-B/16 | 0.996 | 98.8% (9529/9645; CI 98.6–99.0%) | 15/21 | 99.94% vs 99.78% | 61.2% vs 37.2% | 0.867 / 0.877 / 0.881 |
| MobileNetV2 | 0.993 | 98.8% (9529/9645; CI 98.6–99.0%) | 20/26 | 99.94% vs 99.73% | 46.7% vs 28.3% | 0.957 / 0.962 / 0.962 |
| Custom CNN | 0.975 | 98.8% (9528/9645; CI 98.6–99.0%) | 28/37 | 99.91% vs 99.62% | 28.1% vs 18.6% | 0.928 / 0.953 / 0.961 |
| Legacy ViT (third-party reference) | 0.998 | 99.0% (9549/9645; CI 98.8–99.2%) | 2/6 | 99.96% vs 99.94% | 50.0% vs 38.1% | 0.979 / 0.980 / 0.986 |
