# Results (auto-generated)

_Generated 2026-11-14 20:25 by `python -m ml.evaluation.make_results_md` from the JSON reports in `ml/reports/`. Do not edit by hand; re-run the evaluation instead._

## Training runs

| Model | Run directory | Epochs (done / planned) | Wall-clock | Best epoch | Best **validation** acc. | Train images | Stop reason |
|---|---|---|---|---|---|---|---|
| ViT-B/16 | `ml/vit/runs/vit_b16_v1` | 3 / see run args | 158.7 min | 3 | 99.63% | 44907 |  |
| MobileNetV2 | `ml/mobilenet/runs/mnv2_v1` | 8 / 8 | 39.1 min | 8 | 99.72% | 44907 | all epochs completed |
| Custom CNN | `ml/cnn/runs/cnn_v1` | 20 / 20 | 41.9 min | 20 | 99.62% | 44907 | all epochs completed |

Validation accuracy is what checkpoints were *selected* on; it is not a test result.

## Held-out test results

Test split: ml/data/manifest.csv split=test (identical for every model)

| Model | Test images | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Params | Size (MB) | CPU ms (b=1) | GPU ms (b=1) | Training (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ViT-B/16 | 9645 | 99.78% | 99.79% | 99.79% | 99.79% | 99.78% | 85.83 M | 327.4 | 440.5 | 29.2 | 158.7 |
| MobileNetV2 | 9645 | 99.73% | 99.71% | 99.74% | 99.72% | 99.73% | 2.27 M | 8.9 | 30.6 | 8.7 | 39.1 |
| Custom CNN | 9645 | 99.62% | 99.61% | 99.61% | 99.61% | 99.62% | 2.39 M | 9.2 | 24.1 | 2.3 | 41.9 |

* **ViT-B/16** — fine-tuned in this project (ml/vit/train_vit.py) from the pre-trained google/vit-base-patch16-224; new 36-class head  
  checkpoint `ml\vit\runs\vit_b16_v1\best`, SHA-256 `f4f2035107e9b8ce…`
  Most frequent confusions: Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot → Corn_(maize)___Northern_Leaf_Blight (7); Cherry_(including_sour)___healthy → Potato___healthy (3); Tomato___Tomato_Yellow_Leaf_Curl_Virus → Tomato___Bacterial_spot (2); Tomato___Late_blight → Tomato___Early_blight (1); Tomato___Late_blight → Tomato___Bacterial_spot (1)
* **MobileNetV2** — torchvision MobileNet_V2_Weights.IMAGENET1K_V2 (ImageNet-1k pretrained; fine-tuned)  
  checkpoint `ml\mobilenet\runs\mnv2_v1\best.pt`, SHA-256 `e7040435ff2443a4…`
  Most frequent confusions: Tomato___Tomato_Yellow_Leaf_Curl_Virus → Tomato___Bacterial_spot (3); Tomato___Target_Spot → Tomato___Spider_mites Two-spotted_spider_mite (3); Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot → Corn_(maize)___Northern_Leaf_Blight (3); Cherry_(including_sour)___healthy → Potato___healthy (3); Tomato___Bacterial_spot → Tomato___Septoria_leaf_spot (2)
* **Custom CNN** — random initialisation -- trained from scratch  
  checkpoint `ml\cnn\runs\cnn_v1\best.pt`, SHA-256 `6ff817040b7024cd…`
  Most frequent confusions: Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot → Corn_(maize)___Northern_Leaf_Blight (7); Corn_(maize)___Northern_Leaf_Blight → Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot (4); Apple___healthy → Peach___healthy (4); Tomato___Late_blight → Tomato___Early_blight (2); Tomato___Tomato_Yellow_Leaf_Curl_Virus → Tomato___Bacterial_spot (2)

### Reference models (NOT trained in this project)

| Model | Accuracy on this test split | Macro F1 | Provenance |
|---|---|---|---|
| legacy_vit | 99.94% | 99.93% | REFERENCE ONLY: legacy_flask_app/models/trained_model, a fine-tune of the third-party Abhiram4/PlantDiseaseDetectorVit2; its training data and any overlap with this test split are unknown |

## What each model is (do not conflate these)

| Model | Lineage |
|---|---|
| Vision Transformer ViT-B/16 | **Independently fine-tuned in this project** from the public pre-trained `google/vit-base-patch16-224` (ImageNet-pre-trained) with a new 36-class head, on the Plantify train split (`ml/vit/train_vit.py`). |
| MobileNetV2 | **ImageNet-initialised, fine-tuned in this project** (torchvision `IMAGENET1K_V2` weights) on the same train split (`ml/common/train_classifier.py`). Not trained from scratch. |
| Custom 5-block CNN | **Trained from scratch in this project** (random initialisation, no pre-trained weights, 128 px input). |
| Legacy ViT checkpoint | **Third-party reference, NOT part of this project's contribution.** The checkpoint served by the old Flask app, a fine-tune of `Abhiram4/PlantDiseaseDetectorVit2`. Its training data, and any overlap with this test split, are unknown, so its score is not comparable evidence. |

### Test errors (computed from the reported accuracy and test-set size)

| Model | Wrong of N | Accuracy |
|---|---|---|
| ViT-B/16 | 21 of 9645 | 99.78% |
| MobileNetV2 | 26 of 9645 | 99.73% |
| Custom CNN | 37 of 9645 | 99.62% |
| legacy_vit (third-party reference, not trained here) | 6 of 9645 | 99.94% |

The three models trained here are separated by a few tens of test images at most; ViT vs MobileNetV2 is a difference of a handful of images, which should not be read as a ranking. MobileNetV2 and the CNN reached their best *validation* accuracy at their last epoch, i.e. had not clearly converged, so a longer schedule might change the order.

## Latency methodology

* Measured by `ml/evaluation/evaluate_model.py` (`measure_latency` -> `ml/common/evaluation.py::time_callable`) after the test pass of each model.
* **Model forward pass only**: batch size 1, a random 3x(image size)x(image size) tensor already on the device. It excludes image decoding, resizing/normalisation, HTTP and JSON, so end-to-end API latency is higher (the first request after start-up also loads the model).
* 5 warm-up calls, then 30 timed calls with `time.perf_counter`; mean, median, p95 and std are stored in `metrics.json`. GPU timings call `torch.cuda.synchronize()` before and after each call; the reported tables use the mean.
* fp32 (no mixed precision). CPU = Intel i5-10300H, PyTorch default of 4 intra-op threads; GPU = GTX 1650 (4 GB). One job ran at a time, but this is a single run on a laptop, not a controlled benchmark: expect several percent run-to-run variation.

## How to read these results

* **PlantVillage-only evaluation.** The train, validation and test images all come from the same PlantVillage-style collection: single leaves on a plain background, photographed under controlled conditions. The split is grouped by source photo to prevent leakage, but it is still *in-distribution*. These numbers say nothing about field photographs, other crops/diseases, other cameras or lighting. No field-image evaluation has been done.
* The images were not independently re-collected; the project does not record the original download source of this copy of the dataset.
* Validation accuracy was used to choose each checkpoint and no hyper-parameter was tuned on the test split; the training scripts cannot load it (`allow_test=True` exists only in the evaluation script). During development, smoke tests of the evaluation code ran on a few test images with untrained or smoke-test checkpoints; those outputs are marked `partial` and are excluded from every table.
* Per-class results and confusion matrices are in `ml/reports/eval/<run>/` (`metrics.json`, `confusion_matrix.png`, `predictions.csv`). `python -m ml.evaluation.audit_results` recomputes every metric from `predictions.csv` and re-checks hashes, labels and the split.

## RNN (GRU) question-intent model — synthetic data, NOT KCC

_SYNTHETIC template corpus (not KCC, not real user questions); test templates unseen in training._  Both routers are evaluated on questions written by the same author; real farmers' phrasing will differ.

| Router | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| bi-GRU (`ml/chatbot/runs/intent_gru_v1`) | 37.04% | 30.40% | 32.98% |
| keyword rules (previous router) | 68.52% | 69.00% | 67.73% |

378 test questions (phrasing templates unseen in training).

### Deployed behaviour (`python -m ml.chatbot.audit_intent_routers`)

| Router | Accuracy | Macro F1 | Correct |
|---|---|---|---|
| keyword rules | 68.52% | 69.00% | 259 / 378 |
| GRU alone | 37.04% | 30.40% | 140 / 378 |
| deployed hybrid (keyword rules, GRU only fills keyword misses) | 68.52% | 69.00% | 259 / 378 |

Adding the GRU changed **0** of the keyword rules' predictions on these questions, so it does **not** improve on the keyword rules here. The GRU is worse than the keyword rules on its own, and the answers themselves always come from source-grounded retrieval, not from the GRU. The corpus is synthetic and shares an author with the rules, so this is a regression check, not real-world accuracy.

Confusion matrices: `ml/reports/eval/<run>/confusion_matrix.png`; per-class precision/recall/F1: `ml/reports/eval/<run>/metrics.json`.

## Real-world (field) evaluation

The accuracies above are laboratory (PlantVillage) test-split accuracies. Accuracy on independent real-world photographs, the evidence-verification layer and its retrieval evaluation are in
[`FIELD_EVALUATION.md`](FIELD_EVALUATION.md): the primary model reaches 36.7 % there (the 95 % target was not reached). Model evaluation accuracy, per-image prediction confidence and evidence-verification status are three different things.
