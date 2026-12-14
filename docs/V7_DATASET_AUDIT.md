# V7 dataset audit — original 14 crops / 36 classes

*Generated 2026-11-16T22:36:42 by `ml/reports/v7/dataset_manifest.py` and `ml/reports/v7/make_dataset_doc.py`. Everything below was measured by decoding every image and hashing every file; nothing was copied from earlier reports except where a section says so. **No dataset file was modified, moved or deleted.** Machine-readable outputs: `ml/reports/v7/dataset_manifest_summary.json` (per folder) and `ml/reports/v7/dataset_manifest_files.csv` (one row per image: archive, folder, mapped class, in-scope flag, SHA-256, width, height, format, validity, duplicate pointer).*

## 1. Where the datasets are (absolute paths)

| Dataset | Path |
|---|---|
| `Plant_leaf_diseases_dataset_with_augmentation` (archive B) | `C:\Users\Keerthana S\Desktop\spare\Plant_leaf_diseases_dataset_with_augmentation\Plant_leave_diseases_dataset_with_augmentation` |
| `Plant_leave_diseases_dataset_without_augmentation` (archive A) | `C:\Users\Keerthana S\Desktop\spare\Plant_leaf_diseases_dataset_without_augmentation (1)\Plant_leave_diseases_dataset_without_augmentation` |
| `MP_dataset` (the project's own PlantVillage-derived training set; used for comparison and leakage checks) | `C:\Users\Keerthana S\Desktop\spare\MP_dataset` |

Both archives were found only in the project directory (searched: project folder, Desktop, Downloads, Documents, OneDrive; no full-disk search). The matching `.zip` files next to them were read once in an earlier audit and are not needed again.

## 2. Archive-level results

| | A: without augmentation | B: with augmentation | MP_dataset |
|---|---|---|---|
| Images found | 55,448 | 61,486 | 64,204 |
| Decoded without error (valid) | 55,448 | 61,486 | 64,203 |
| Corrupted / unreadable | 0 | 0 | 1 |
| Byte-identical duplicate files inside the archive | 23 | 212 | 18 |
| Images in the 36 original classes | 53,054 | 58,343 | 64,204 |
| Images excluded (out of scope) | 2,394 | 3,143 | 0 |
| Max / min class size inside the 36 classes (imbalance) | 36.23× | 5.51× | 3.48× |
| Formats | {'JPEG': 55447, 'PNG': 1} | {'JPEG': 61485, 'PNG': 1} | {'JPEG': 64202, 'WEBP': 1, '': 1} |
| Most common dimensions | {'256x256': 54305, '256x192': 1143} | {'256x256': 55409, '204x204': 4564, '256x192': 1143, '350x350': 370} | {'256x256': 64199, '480x334': 1, '400x533': 1, '866x1390': 1, '474x432': 1} |

**Overlap by SHA-256 (distinct files):** MP_dataset in with_augmentation: 35,390; MP_dataset in without_augmentation: 35,352; with_augmentation in MP_dataset: 35,390; with_augmentation in without_augmentation: 55,425; without_augmentation in MP_dataset: 35,352; without_augmentation in with_augmentation: 55,425.

Reading: every distinct file of A is also in B (A ⊂ B), and about 64 % of A's distinct files are byte-identical to files already in `MP_dataset`. The MP_dataset's one 'corrupt' file is a pre-existing 0-byte file (Tomato mosaic virus `597a2eac…_270deg.JPG`) already documented in `docs/DATASETS.md`, excluded from the manifest; none of the other 181,137 images is corrupt.

## 3. Folder → class mapping and strict filtering

The authoritative mapping is `ml/data/class_mapping.json` (36 classes, 14 crops; verified identical in the ViT and MobileNetV2 checkpoints, the manifests and the knowledge base by `ml/reports/v7/verify_class_scope.py` → `class_scope_check.json`, status PASS). Six Mendeley folder names are shortened versions of the mapped names (Cherry, Corn); they are mapped by an explicit alias table, never by fuzzy matching. Three folders are **excluded**:

| Excluded folder | Images (B / A) | Reason |
|---|---|---|
| `Apple___Apple_scab` | 1,000 / 630 | out of the original 36-class scope (extra Apple disease) |
| `Apple___Black_rot` | 1,000 / 621 | out of the original 36-class scope (extra Apple disease) |
| `Background_without_leaves` | 1,143 / 1,143 | not a plant class (background folder) |

Note: *Apple___Black_rot* (apple) is **not** the same as *Grape___Black_rot*; similar names were never treated as equivalent.

### Per-class accounting (the 36 classes)

| Mapped class | Mendeley folder | B images | A images | MP_dataset | B dup. | A dup. | Corrupt (B/A/MP) |
|---|---|---|---|---|---|---|---|
| Apple___Cedar_apple_rust | `Apple___Cedar_apple_rust` | 1,000 | 275 | 877 | 168 | 0 | 0/0/0 |
| Apple___healthy | `Apple___healthy` | 1,645 | 1,645 | 2,008 | 7 | 7 | 0/0/0 |
| Blueberry___healthy | `Blueberry___healthy` | 1,502 | 1,502 | 1,816 | 0 | 0 | 0/0/0 |
| Cherry_(including_sour)___Powdery_mildew | `Cherry___Powdery_mildew` | 1,052 | 1,052 | 1,685 | 0 | 0 | 0/0/0 |
| Cherry_(including_sour)___healthy | `Cherry___healthy` | 1,000 | 854 | 1,826 | 0 | 0 | 0/0/0 |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | `Corn___Cercospora_leaf_spot Gray_leaf_spot` | 1,000 | 513 | 1,642 | 0 | 0 | 0/0/0 |
| Corn_(maize)___Common_rust_ | `Corn___Common_rust` | 1,192 | 1,192 | 1,907 | 0 | 0 | 0/0/0 |
| Corn_(maize)___Northern_Leaf_Blight | `Corn___Northern_Leaf_Blight` | 1,000 | 985 | 1,908 | 0 | 0 | 0/0/0 |
| Corn_(maize)___healthy | `Corn___healthy` | 1,162 | 1,162 | 1,859 | 0 | 0 | 0/0/0 |
| Grape___Black_rot | `Grape___Black_rot` | 1,180 | 1,180 | 1,888 | 0 | 0 | 0/0/0 |
| Grape___Esca_(Black_Measles) | `Grape___Esca_(Black_Measles)` | 1,383 | 1,383 | 1,920 | 0 | 0 | 0/0/0 |
| Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | 1,076 | 1,076 | 1,724 | 0 | 0 | 0/0/0 |
| Grape___healthy | `Grape___healthy` | 1,000 | 423 | 1,692 | 0 | 0 | 0/0/0 |
| Orange___Haunglongbing_(Citrus_greening) | `Orange___Haunglongbing_(Citrus_greening)` | 5,507 | 5,507 | 2,010 | 0 | 0 | 0/0/0 |
| Peach___Bacterial_spot | `Peach___Bacterial_spot` | 2,297 | 2,297 | 1,838 | 0 | 0 | 0/0/0 |
| Peach___healthy | `Peach___healthy` | 1,000 | 360 | 1,728 | 0 | 0 | 0/0/0 |
| Pepper,_bell___Bacterial_spot | `Pepper,_bell___Bacterial_spot` | 1,000 | 997 | 1,913 | 0 | 0 | 0/0/0 |
| Pepper,_bell___healthy | `Pepper,_bell___healthy` | 1,478 | 1,478 | 1,988 | 0 | 0 | 0/0/0 |
| Potato___Early_blight | `Potato___Early_blight` | 1,000 | 1,000 | 1,939 | 0 | 0 | 0/0/0 |
| Potato___Late_blight | `Potato___Late_blight` | 1,000 | 1,000 | 1,939 | 0 | 0 | 0/0/0 |
| Potato___healthy | `Potato___healthy` | 1,000 | 152 | 1,824 | 0 | 0 | 0/0/0 |
| Raspberry___healthy | `Raspberry___healthy` | 1,000 | 371 | 1,781 | 0 | 0 | 0/0/0 |
| Soybean___healthy | `Soybean___healthy` | 5,090 | 5,090 | 2,022 | 0 | 0 | 0/0/0 |
| Squash___Powdery_mildew | `Squash___Powdery_mildew` | 1,835 | 1,835 | 1,736 | 0 | 0 | 0/0/0 |
| Strawberry___Leaf_scorch | `Strawberry___Leaf_scorch` | 1,109 | 1,109 | 1,774 | 0 | 0 | 0/0/0 |
| Strawberry___healthy | `Strawberry___healthy` | 1,000 | 456 | 1,824 | 0 | 0 | 0/0/0 |
| Tomato___Bacterial_spot | `Tomato___Bacterial_spot` | 2,127 | 2,127 | 1,702 | 0 | 0 | 0/0/0 |
| Tomato___Early_blight | `Tomato___Early_blight` | 1,000 | 1,000 | 1,920 | 0 | 0 | 0/0/0 |
| Tomato___Late_blight | `Tomato___Late_blight` | 1,909 | 1,909 | 1,851 | 8 | 8 | 0/0/0 |
| Tomato___Leaf_Mold | `Tomato___Leaf_Mold` | 1,000 | 952 | 1,882 | 0 | 0 | 0/0/0 |
| Tomato___Septoria_leaf_spot | `Tomato___Septoria_leaf_spot` | 1,771 | 1,771 | 1,745 | 0 | 0 | 0/0/0 |
| Tomato___Spider_mites Two-spotted_spider_mite | `Tomato___Spider_mites Two-spotted_spider_mite` | 1,676 | 1,676 | 1,741 | 0 | 0 | 0/0/0 |
| Tomato___Target_Spot | `Tomato___Target_Spot` | 1,404 | 1,404 | 1,827 | 0 | 0 | 0/0/0 |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 5,357 | 5,357 | 1,961 | 0 | 0 | 0/0/0 |
| Tomato___Tomato_mosaic_virus | `Tomato___Tomato_mosaic_virus` | 1,000 | 373 | 581 | 0 | 0 | 0/0/1 |
| Tomato___healthy | `Tomato___healthy` | 1,591 | 1,591 | 1,926 | 6 | 6 | 0/0/0 |

### Image dimensions and formats per class

Every class is JPEG, 256 × 256 pixels, **except** the entries below (all measured; the full per-class table is `ml/reports/v7/dataset_dims_per_class.json`). The augmented archive pads its small classes up to 1,000 images with 204 × 204 rescaled / cropped copies; the 1,143 images of 256 × 192 pixels in the archives are all in the excluded background folder; two MP_dataset classes contain the extra web photographs documented in `docs/DATASETS.md`.

| Class | Archive | Dimensions (image count) |
|---|---|---|
| Cherry_(including_sour)___healthy | with augmentation | 256x256: 854, 204x204: 146 |
| Cherry_(including_sour)___Powdery_mildew | MP dataset | 256x256: 1683, 480x334: 1, 400x533: 1 |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | with augmentation | 256x256: 513, 204x204: 487 |
| Corn_(maize)___Northern_Leaf_Blight | with augmentation | 256x256: 985, 204x204: 15 |
| Grape___healthy | with augmentation | 204x204: 577, 256x256: 423 |
| Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | MP dataset | 256x256: 1722, 866x1390: 1, 474x432: 1 |
| Peach___healthy | with augmentation | 204x204: 640, 256x256: 360 |
| Pepper,_bell___Bacterial_spot | with augmentation | 256x256: 997, 204x204: 3 |
| Potato___healthy | with augmentation | 204x204: 848, 256x256: 152 |
| Raspberry___healthy | with augmentation | 204x204: 629, 256x256: 371 |
| Strawberry___healthy | with augmentation | 204x204: 544, 256x256: 456 |
| Tomato___Leaf_Mold | with augmentation | 256x256: 952, 204x204: 48 |
| Tomato___Tomato_mosaic_virus | with augmentation | 204x204: 627, 256x256: 373 |
| Tomato___Tomato_mosaic_virus | MP dataset | 256x256: 580, 0x0: 1 |

Formats: JPEG everywhere except one PNG per Mendeley archive and one WEBP in MP_dataset (the documented extra web photograph).


Class imbalance: A is strongly unbalanced (largest class ≈ 36× the smallest, driven by Orange HLB and Soybean healthy against small classes such as Apple Cedar rust / Peach healthy), B partly levels it with augmented copies (5.5×), MP_dataset is capped (3.5×).

## 4. Augmentation, lineage and leakage

* **File names carry no lineage.** Both archives name files `image (N).JPG`; the original PlantVillage identifier that would link an original to its augmented variants is gone. Lineage therefore had to be recovered by content: the earlier Mendeley audit (`docs/MENDELEY_TWO_DATASET_AUDIT.md`, SIFT-style local-feature matching, reports in `ml/reports/mendeley/`) verified that of B's 6,006 files that are not in A, 3,995 + 1,244 are flipped / rotated / rescaled copies of a known photograph and 515 + 57 are probable heavily transformed copies — **B = A + augmentation**.
* **MP_dataset** (the project's training set) keeps the PlantVillage identifier, so its split is *grouped by original photograph* (`group` column of `ml/data/manifest.csv`; 0 groups cross a split, validated by `ml/data/validate_split.py`).
* **Decision — the Mendeley archives were not added to any training split.** Reasons (all measured): (1) A ⊂ B, so adding both would double-count; (2) ≈ 64 % of A is already in MP_dataset (including its validation / test partitions), so adding it would **leak test images into training**; (3) lineage of the remainder cannot be reconstructed from names, so a random split would put an original in one split and its augmented copies in another; (4) the ≈ 11,115 candidate new images are PlantVillage-style laboratory photographs (classifier probe: only 5.9 % look web/field-like), i.e. more of the data type the models already saturate (99 % laboratory accuracy) and not the field variation that limits real-world accuracy; (5) no new independent sealed evaluation set exists to measure any benefit.
* **Augmentation policy kept:** augmentation is applied only inside training (`ml/common` transforms); validation and test sets are never augmented. In V7 the only augmentation applied to evaluation images is the *synthetic degradation robustness test* (§ of `V7_REAL_WORLD_PHOTO_EVALUATION.md`), which is a measurement, not training data.
* **Not an independent test:** the non-augmented archive A is not an independent real-world test set — it is PlantVillage-style data, 64 % of it already in the project.

## 5. Conclusion for the project

Both archives contain exactly the 36 original classes plus three out-of-scope folders (excluded). They were audited, mapped and filtered, but they add **no field photographs and no verified new independent data**, so they were kept as read-only reference material and the served models were not retrained on them. The photographs that matter for real-world accuracy are the web / field collections listed in `docs/REALWORLD_DATASET_V3.md`; their composition and the accuracy per collection are in `docs/V7_REAL_WORLD_PHOTO_EVALUATION.md`.
