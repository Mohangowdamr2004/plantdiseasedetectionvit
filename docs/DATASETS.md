# Datasets

## 1. Image dataset — `MP_dataset/`

| Property | Value (verified 2026-11-14) |
|---|---|
| Layout | `MP_dataset/<Crop>___<Condition>/<image>.JPG`, 36 class folders, 14 crops |
| Naming | PlantVillage-style (`Tomato___Late_blight`, `Pepper,_bell___healthy`, …) |
| Files on disk | 64,204 |
| Images in the prepared manifest | **64,199** (all 256 × 256, all decode) |
| Class imbalance | 3.49× (largest / smallest class: Soybean healthy 2,022 files vs Tomato mosaic virus 581) |
| Provenance | The folder naming matches the public PlantVillage dataset. **The project does not record where this particular copy was downloaded from, so provenance is "PlantVillage-style, source copy not documented"**. If you need a citation for the report, cite the PlantVillage dataset (Hughes & Salathé, 2015) *after* confirming this is that dataset. |
| `.gitignore` | `MP_dataset/` is excluded from git (size). |

PlantVillage images are photographed on a uniform background under controlled conditions. Models trained on them are known to
transfer poorly to field photos; see `docs/KNOWN_ISSUES.md`.

### Excluded files (5, on disk but not in `ml/data/manifest.csv`)

| File | Reason |
|---|---|
| `Cherry_(including_sour)___Powdery_mildew/WhatsApp Image 2026-09-18 at 9.59.50 PM.jpeg` | not a PlantVillage filename (an extra photo) |
| `Cherry_(including_sour)___Powdery_mildew/cherry-mildewfig7.jpg` | not a PlantVillage filename |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)/OIP.webp` | not a PlantVillage filename |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)/mottled-dried-disease-damaged-grape-leaves-3CNN34F.jpg` | not a PlantVillage filename (stock-photo name) |
| `Tomato___Tomato_mosaic_virus/597a2eac-…___PSU_CG 2210_270deg.JPG` | **0-byte file, cannot be decoded** (checked this session) |

None of these files was modified or deleted.

## 2. Split — `ml/data/manifest.csv`

Created earlier by `ml/data/prepare_plantvillage.py` (grouped, leakage-aware split). Columns: `path,label,group,split`.

| Split | Images | Share |
|---|---|---|
| train | 44,907 | 69.9 % |
| val | 9,647 | 15.0 % |
| test | 9,645 | 15.0 % |

How leakage is prevented: PlantVillage ships each photographed leaf several times (rotations / flips / colour variants: the
`_90deg`, `_flipLR`, `_newGRR` … suffixes share one UUID). Images are grouped by source photo (38,565 groups), near-duplicate
groups are merged with a perceptual hash, and **whole groups** are assigned to one split. `ml/common/plantvillage_data.py`
refuses to load the test split unless the caller passes `allow_test=True`; only `ml/evaluation/evaluate_model.py` does.

### Validation performed in this session (all re-runnable)

| Check | Command | Result |
|---|---|---|
| Existence, decodability, byte-duplicates, counts | `python ml/data/audit_dataset.py` → `ml/reports/dataset_audit.json` | 0 missing, **0 unreadable**; 18 exact-duplicate groups, **all inside a single split** (0 across splits, 0 across classes) |
| Split leakage + near-duplicates + mapping | `python ml/data/validate_split.py --hash-audit --report ml/reports/split_validation_rerun_2026-11-14.json` | **all checks passed** (0 leaking groups, 0 leaking source photos within or across classes, 0 cross-split near-duplicate pairs, max per-class proportion deviation 0.004) |
| Class mapping consistency | `pytest tests/test_models_and_data.py` | folders = manifest = `ml/data/class_mapping.json` (36 classes, sorted order) |

Decision: the existing split is valid, so it was **kept unchanged**; no corrected manifest was needed.
Note on the 18 duplicate groups: they are identical files inside one split (harmless for leakage; slightly reduces the effective
number of distinct training images).

## 3. Knowledge base — `legacy_flask_app/knowledge_base/`

36 Markdown files (`<crop>/<condition>.md`, one per class, 14 crop folders). Sections: Plant, Disease,
Symptoms, Causes, Environmental Conditions, Treatment, Prevention, Crop Management, Immediate Action, Warning Signs, Can It Spread,
Distinguishing Features, When To Consult An Expert.
**Provenance: project-authored reference text without literature citations** (it cannot be traced to a source from inside this
repository). The assistant therefore labels answers "from the knowledge base", never "peer-reviewed". Preserved unchanged
(backup in `backups/pre_mission_2026-11-14/knowledge_base/`). A test (`test_knowledge_base_contains_no_dosage_style_numbers`)
asserts that no document contains application rates.

`legacy_flask_app/disease_description.json` (44 entries: description / cause / treatment / prevention) is used for the diagnosis
page; it covers all 36 classes.

## 4. KCC (Kisan Call Centre) data — NOT available

No KCC dataset exists anywhere in this project, and none was downloaded or fabricated. The architecture's RNN-on-KCC block is therefore
**not implemented as specified**; instead a GRU intent model is trained on a *synthetic* corpus (`ml/chatbot/data/`, provenance in `corpus_meta.json`). To add it later: obtain the official KCC records (data.gov.in "Kisan Call Centre"
query–answer logs), verify the licence, clean/deduplicate, and evaluate retrieval quality on held-out questions *before* claiming
any benefit over the TF-IDF retriever now in use.

## 5. Image-validation evaluation collections (NOT part of training)

Built by `python -m ml.ood.build_ood_collection` into `ml/ood/collection/` and `ml/ood/field/` (generated, git-ignored, ≈100 MB; `manifest.csv` records source dataset, license, original size, source index and the dev/test half of every image; seed 2026).
They are used **only** to evaluate and calibrate image validation; no classifier was trained or fine-tuned on them. Not redistributed.

| Collection | Source (Hugging Face Hub) | License | Images (dev / test) |
|---|---|---|---|
| flowers | `nkirschi/oxford-flowers` (Oxford Flowers-102, test shard) | unknown | 97 / 103 |
| animals | `enterprise-explorers/oxford-pets` (cats, dogs) | cc-by-sa-4.0 | 106 / 94 |
| humans | `huggan/CelebA-faces-with-attributes` (shard 0; **face portraits only**) | CelebA: non-commercial research | 99 / 101 |
| buildings | `SablikJan/europe-landmarks-classification` | cc-by-sa-4.0 | 101 / 99 |
| ground / soil | `texturedesign/td01_natural-ground-textures` (test set; 512 px crops of 12 texture photographs) | cc-by-nc-4.0 | 99 / 101 |
| unfamiliar leaves | `Project-AgML/blackgram_plant_leaf_disease_classification`, `Project-AgML/three_plant_leaf_disease_classification` (raw; Aegle marmelos, hog plum, lemon) | cc-by-4.0 | 102 / 97 |
| field photographs of supported crops | `agyaatcoder/PlantDoc` (PlantDoc test split, 236 images; 226 map to a class of this project) | cc-by-4.0 | – (never used for selection) |

Excluded on purpose: `Begati/african-common-crops` (a re-upload of PlantVillage, which would contaminate an "unfamiliar crop" test) and `poojan-s/medicinal-leaf-classification-dataset` (only augmented copies of three species, so dev and test halves would share near-duplicates).
Also used: the 4 readable non-PlantVillage photographs of supported crops that sit in `MP_dataset/` (listed under "Excluded files" above).
Plant presence uses the pretrained OpenAI CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, revision `3d74acf9…`, weights SHA-256 in the validation config), zero-shot and unmodified.
Caveats: dev and test halves are split by image hash and may share sources (overlapping crops, same pet); the human category contains faces only; "ground / soil" are ground textures, not necessarily agricultural soil; PlantDoc labels are matched to this project's classes at class level only.

## 6. External real-world field datasets and the reference index (image-aware analysis)

Downloaded by `python -m ml.field.download_external` into the Hugging Face cache (not redistributed); standardised by `ml/field/build_external_sets.py` into `ml/field/data/` (longest side ≤ 768 px,
git-ignored) with one manifest (`ml/field/data/manifest.csv`: path, dataset, source category, mapped class, supported flag, licence, source index).

| Dataset | Hugging Face id | Licence | Role | Notes |
|---|---|---|---|---|
| PlantDoc train | `agyaatcoder/PlantDoc` | cc-by-4.0 | reference (half) + development (half), split by near-duplicate groups | web photographs of 13 species |
| PlantDoc test | `agyaatcoder/PlantDoc` | cc-by-4.0 | **external test** | 236 images, 63 near-duplicates of reference/dev removed |
| PlantWild | `uqtwei2/PlantWild` | cc-by-nc-nd-4.0 (research use only) | **external test** | 89 web classes; mapped to the 36 classes where a counterpart exists, else *unsupported* |
| Plant Pathology 2021 (FGVC8) | `timm/plant-pathology-2021` | apache-2.0 | **external test** | real apple-orchard photographs; single-label rust / healthy images only; one train shard + the validation split |
| DigiGreen Crop Disease Images | `DigiGreen/Crop_Disease_Images` | cc-by-4.0 | **external test** | smallholder-farmer photographs annotated by agronomists |
| PlantVillage-style `MP_dataset/` train subset | project copy (§1) | see §1 | reference index (1,080 laboratory photographs) | |
| Unrelated photographs (§5) | various | per file | development half (tuning) / test half (false acceptance) | |

* **Separation.** PlantDoc-train images were divided into reference / development by connected components of near-duplicates (CLIP cosine ≥ 0.95), so duplicates never straddle the two roles. Test sets are
  different datasets; any test image that is a near-duplicate of a reference or development image is excluded and counted (`ml/reports/field/roles_report.json`). Plant / photographer identity is not
  recorded by these datasets, so this is an approximation of “separate by source / plant”.
* **Label mapping.** Dataset categories were mapped to the 36 Plantify classes by explicit tables written by the project author (`PLANTDOC_TO_CLASS`, `ml/field/plantwild_mapping.json`); they were not independently audited.
  Categories without a counterpart (other crops, or other diseases of supported crops) are *unsupported*; they measure false acceptance and are not part of accuracy. PlantWild unsupported categories are capped
  (150 / 40 / 40 images per group, see the mapping file) to keep the sets balanced; this is a sampling choice, not a selection on model outcome.
* **No training.** None of these images was used to train or fine-tune any classifier. Real-world reference photographs are used only as retrievable *evidence*; development images only to choose thresholds.
* **Reference index** `backend/rag_store/` (generated, 74 MB, local Qdrant): 2,188 image vectors (1,280-d) with payload ref_id, label, crop, source (lab / field), dataset, licence, plus 256-px thumbnails; and 396 knowledge-base passage vectors (384-d).
  The knowledge base text itself is the preserved `legacy_flask_app/knowledge_base/` (project-authored, no literature citations).
* Results: `docs/FIELD_EVALUATION.md`.
