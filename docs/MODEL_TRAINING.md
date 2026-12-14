# Model training and evaluation

All numbers produced by runs are in **`docs/RESULTS.md`** (auto-generated from the JSON reports — do not copy numbers by hand).
This page documents *how* models are trained and evaluated.

## 1. Protocol (identical for the three models)

* Data: `ml/data/manifest.csv` (train 44,907 / val 9,647 / test 9,645; leakage-checked, see `docs/DATASETS.md`).
* Training scripts load **train and validation only**; `load_split("test")` raises `PermissionError` unless `allow_test=True`,
  which only `ml/evaluation/evaluate_model.py` passes. Each `training_summary.json` records `"test_split_used": false`.
* **Checkpoint selection** = highest *validation* accuracy (ties → lower validation loss). The test set is evaluated once, after
  training, from the saved best checkpoint.
* Loss: cross-entropy with label smoothing 0.1 and sqrt-inverse-frequency class weights computed on the train split.
* Optimiser AdamW (weight decay), linear warm-up (5 %) + cosine decay, gradient clipping 1.0, seed 42, seeded workers.
* Augmentation (train only): RandomResizedCrop (scale 0.6–1), horizontal flip, vertical flip p=0.2, rotation ±15°, ColorJitter.
  Evaluation: bilinear resize to the model's input size → tensor → normalise.
* Metrics (`ml/common/evaluation.py`, scikit-learn): accuracy, macro and weighted precision/recall/F1, per-class report, confusion
  matrix (+ row-normalised PNG), most frequent confusions, mean confidence on correct vs wrong predictions, parameters, checkpoint
  size, batch-1 latency (30 timed runs after 5 warm-ups) on CPU and — when evaluating on GPU — on the GPU, and the training
  wall-clock read from the run's `training_summary.json`.

## 2. Hardware findings (measured, GTX 1650 4 GB)

| Model | fp32 throughput | fp16 autocast throughput |
|---|---|---|
| ViT-B/16, batch 8, synthetic data | 14.2 img/s | 2.8 img/s |
| Custom CNN (128 px), batch 64 | 414.6 img/s | 94.1 img/s |
| MobileNetV2 (224 px) fp32, batch 16–24 | ≈180 img/s | — |

The GTX 1650 has no tensor cores, so **mixed precision is 4–5× slower**; AMP is therefore *off* by default (`--amp` to enable).
The earlier smoke run in `ml/vit/runs/smoke/` used fp16 and its 2.4 img/s is an artefact of that. Usable VRAM is ≈2.3 GiB after
the CUDA context, so ViT-B/16 fp32 uses batch 4 × gradient-accumulation 8 (effective 32); batch 8 ran out of memory.
DataLoader: 4 workers (4 physical cores), each limited to 1 torch thread; benchmarks showed the loader delivers 770 img/s
(128 px) / 370 img/s (224 px), never the bottleneck.

## 3. ViT-B/16 (priority model)

* Base: `google/vit-base-patch16-224` (pre-trained ImageNet-21k, fine-tuned ImageNet-1k). New 36-way head
  (`ignore_mismatched_sizes`), all 85.8 M parameters trained → **fine-tuning, not training from scratch**.
* Config used: lr 5e-5 (backbone) / 5e-4 (head), weight decay 0.05, 3 epochs, batch 4 × 8, `--max-minutes 190`, seed 42, fp32.
* Command:
  ```
  .venv-plantify\Scripts\python.exe -m ml.vit.train_vit --run-name vit_b16_v1 --epochs 3 --batch-size 4 --grad-accum 8 --workers 4 --max-minutes 190
  ```
  Outputs in `ml/vit/runs/vit_b16_v1/`: `best/` (HF checkpoint selected on validation accuracy), `last.pt` (resumable;
  `--resume`), `history.json`, `training_curves.png`, `training_summary.json`, `train.log`.
* Explainability: `ml/vit/vit_explainability.py` (attention rollout, Abnar & Zuidema 2020) — requires the eager attention
  implementation; the backend loads the ViT with `eager_attention=True`.
* The training budget (3 epochs) is limited by hardware (≈55 min/epoch); the actual completed epochs and wall-clock are in
  `docs/RESULTS.md`. If the run stopped early (`--max-minutes`), `stop_reason` says so and the LR schedule was not completed.

## 4. MobileNetV2

* torchvision `mobilenet_v2` with `IMAGENET1K_V2` weights (downloaded by torchvision, ≈14 MB) → fine-tuned; classifier replaced by
  `Dropout(0.3) → Linear(1280, 36)`. If the download fails the script **raises** instead of silently training from scratch.
* Config: lr 3e-4 (backbone) / 2e-3 (head), weight decay 0.01, up to 8 epochs (early stop patience 4), batch 24, fp32.
  ```
  .venv-plantify\Scripts\python.exe -m ml.common.train_classifier --arch mobilenetv2 --run-name mnv2_v1 --epochs 8 --batch-size 24 --patience 4
  ```

## 5. Custom CNN

* `ml/cnn/cnn_model.py`: 5 blocks of (Conv3×3-BN-ReLU)×2 + MaxPool (32→64→128→256→256), global average pooling, dropout, 2-layer
  classifier; 2,391,428 parameters; **random initialisation (Kaiming)** — trained from scratch at 128 px.
* Config: lr 2e-3, weight decay 0.01, up to 20 epochs (patience 6), batch 64, fp32.
  ```
  .venv-plantify\Scripts\python.exe -m ml.common.train_classifier --arch cnn --run-name cnn_v1 --epochs 20 --batch-size 64 --patience 6
  ```
* It is a compact baseline; it makes no claim of equivalence with the pre-trained models.

## 5b. RNN (bi-GRU) question-intent model — synthetic data, NOT KCC

* Task: classify a question into 13 intents (the 11 knowledge-base sections it can be answered from, `LIST_DISEASES`,
  `OUT_OF_SCOPE`). The model never writes an answer; the answer is retrieved verbatim from the knowledge base.
* Data: `python -m ml.chatbot.build_corpus` generates 2,160 questions from hand-written phrasing templates filled with crop/disease
  names from the knowledge base (`ml/chatbot/data/corpus_meta.json` records the provenance). **This is not KCC data and not real user
  questions.** The split is by *template* (val/test phrasings never appear in training), checked by a test.
* Model: embedding 64 → bidirectional GRU 96 → masked max-pool → dropout → linear; crop/disease names are replaced by placeholder tokens
  before tokenising (`EntityMasker`); word-dropout 0.15; AdamW; best epoch chosen on validation accuracy; CPU only.
* Command: `python -m ml.chatbot.train_intent_gru --run-name intent_gru_v1` → `ml/chatbot/runs/intent_gru_v1/`
  (`best.pt`, `history.json`, `training_summary.json`, `test_report.json`).
* **Measured outcome (see `test_report.json`, 378 held-out-template questions):** the GRU reaches only 37.0 % accuracy (macro-F1 0.304),
  *below* the keyword-rule router (68.5 %). It over-fits the 96 training phrasings. On this synthetic set its recall for the
  out-of-scope class is 100 % (42 questions) vs 57 % for the rules, **but that capability is not used by the chatbot**.
* **What is actually deployed** (re-measured by `python -m ml.chatbot.audit_intent_routers` → `ml/reports/intent_router_audit.json`): the keyword
  rules run first, and the GRU is consulted only to fill an intent the rules missed (confidence ≥ 0.5, never for out-of-scope/listing).
  On the 378 test questions this hybrid scores **68.52 %, identical to the keyword rules, and changes 0 predictions** — the GRU currently adds
  no measurable benefit. (An earlier draft of this section quoted a 72.2 % hybrid that also used the GRU to reject off-topic questions; that
  rejection step was never implemented, so the figure does not describe the shipped system and was removed.) Off-topic questions are
  handled by the retrieval relevance floors and fall back without the GRU.
* Both routers were evaluated on questions written by the same author, so the numbers say little about real farmers' phrasing. A real
  KCC corpus is the obvious way to improve this model.

## 6. Evaluation and comparison

```
python -m ml.evaluation.evaluate_model --model vit         --checkpoint ml/vit/runs/vit_b16_v1/best     --name vit_b16_v1
python -m ml.evaluation.evaluate_model --model mobilenetv2 --checkpoint ml/mobilenet/runs/mnv2_v1/best.pt --name mnv2_v1
python -m ml.evaluation.evaluate_model --model cnn         --checkpoint ml/cnn/runs/cnn_v1/best.pt       --name cnn_v1
python -m ml.evaluation.evaluate_model --model vit --checkpoint legacy_flask_app/models/trained_model --name legacy_vit_eval --provenance "REFERENCE ONLY ..."
python -m ml.evaluation.compare_models --reference legacy_vit=legacy_vit_eval
python -m ml.evaluation.make_results_md          # -> docs/RESULTS.md
```
* The evaluator aborts if a checkpoint's class order differs from `class_mapping.json`.
* `--limit N` produces a report flagged `"partial": true`, which `compare_models` refuses to include.
* The legacy ViT is evaluated on the same test split **only as a labelled reference**: its training data is unknown and may
  overlap with this test split, so its score must not be presented as this project's result.
* `ml/run_pipeline_after_vit.sh` chains the whole sequence (one GPU job at a time); its log is `ml/pipeline_after_vit.log`.

## 7. Runs executed in this session (pipeline checks vs real runs)

| Run | Purpose | Real result? |
|---|---|---|
| `ml/vit/runs/smoke` (earlier, fp16) | speed check, 640 images | no |
| `ml/vit/runs/smoke_fp32`, `ml/cnn/runs/smoke_cnn`, `smoke_cnn2` | verify trainers/OOM/throughput | **no** — tiny subsets, 1–2 epochs |
| `ml/vit/runs/vit_b16_v1` | full ViT fine-tune | see `docs/RESULTS.md` |
| `ml/mobilenet/runs/mnv2_v1`, `ml/cnn/runs/cnn_v1` | full runs | see `docs/RESULTS.md` |

Smoke runs are kept only as evidence that the scripts execute; their (low) accuracies are meaningless.

## 8. Reproducibility notes
Seed 42 for Python/NumPy/PyTorch and DataLoader workers; cuDNN non-deterministic kernels mean bit-exact repeats are not guaranteed.
Library versions: torch 2.6.0+cu118, torchvision 0.21.0, transformers 4.44.2 (`.venv-plantify`).
