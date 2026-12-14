# Plantify V7 — viva notes (concise)

*Numbers are the measured ones from `V7_ACCURACY_REPORT.md`, `V7_REAL_WORLD_PHOTO_EVALUATION.md` and `V7_RAG_EVALUATION.md`. "Development set" = 2,263 real photographs that influenced earlier development: **not an independent test**. If you are asked for "the accuracy", give the short answer, then the honest qualification.*

## Numbers to quote (exact, with what each one is)
| Number | What it is | Say it like this |
|---|---|---|
| **80.25 %** (CI 78.6–81.8) | fused accuracy on **2,263 real photographs, 32 classes: the development set** | "on the development set, which influenced earlier development, so it is not an independent test" |
| **70.9 %** (CI 65.5–75.9) | the same fusion on the **two collections never seen in training** (DigiGreen + PlantDoc test, **289** photographs) | "my best estimate for a new farm or camera, still development data" |
| **98.4 %** at **16.1 %** coverage | accuracy among **Confirmed** results (365 of 2,263) | "when it confirms, it is right 98 times in 100, but it only confirms about one photograph in six" |
| **88.1 %** at **24.1 %** coverage | accuracy among **Probable** results (545 of 2,263) | "a lead, not a diagnosis: no treatment plan" |
| 0.62 % / 2.7 % | falsely **Confirmed**: 962 unsupported-crop photographs / 1,500 unsupported-condition photographs of supported crops | "rare but not zero" |
| 448 / 104 / 178 | pytest / Vitest / real-browser checks, all passing at the end of the V7 run | "re-run in the final pass: see `V7_FINAL_COMPLETION_REPORT.md`" |
| **Never say** | "90 %", "91 %", "92 %" as the system's accuracy; "test accuracy" for 80.25 %; "99.8 %" for the served models | 99.8 % is the *original* laboratory-trained ViT on laboratory images (served models: 98.9 % / 98.3 % on PlantVillage validation) |

## The 30-second answer
Plantify classifies a leaf photograph into one of **36 classes of 14 crops** with two models (ViT-B/16 and MobileNetV2) fused into one calibrated score, says whether the result is **Confirmed, Probable, Uncertain, Possibly unsupported or Unsuitable image**, shows attention / Grad-CAM maps and cited knowledge-base text, and answers follow-up questions without inventing facts.
The original laboratory-trained ViT reaches 99.8 % on clean laboratory images; the served models reach **80.25 % on 2,263 real photographs of the development set** (70.9 % on 289 photographs of two collections it had never seen), and **98.4 % among the 16.1 % of photographs it confirms**. It does **not** reach 90 % real-world accuracy, and does not claim to.

## Why ViT-B/16?
* A Vision Transformer cuts the image into 16 × 16 patches and lets every patch attend to every other, so it models **global context** (leaf shape, lesion pattern across the leaf). It was pre-trained on ImageNet, which transfers well when field data are scarce (8.6 k field photographs).
* It was the best single model here: 76.4 % vs 70.9 % for MobileNetV2 on real photographs, and it is more robust to blur, darkness and over-exposure (see robustness table).
* Cost: 85.8 M parameters, 327 MB, 29 ms on the GPU but 441 ms on the CPU per image (model forward pass, `model_comparison.json`). Do not confuse this with the measured end-to-end API times: ViT request ≈ 70 ms, fused analysis ≈ 0.51 s (0.69 s with both maps) because V7 runs four extra crop/mirror passes per model. Its **attention rollout** gives an explanation map.

## Why MobileNetV2?
* Depthwise-separable convolutions with inverted residuals: 2.3 M parameters, 9 MB, 9 ms (GPU) / 31 ms (CPU). It is the model that could run on a phone.
* Its errors differ from the ViT's, which is what fusion exploits; its **Grad-CAM** is a second, different explanation.
* Weaker on real photographs (70.9 %) and much less robust to strong blur (27 % vs 54 %).

## Why two models, and how does fusion work?
Two models with different architectures make different mistakes: either is right on 83.9 % of photographs while the better one alone is right on 76.4 % (the fused answer is right on 80.25 %). Fusion is **log-linear**: `score(c) = 0.7·log softmax(ViT/T₁) + 0.3·log softmax(MobileNetV2/T₂)`, then a softmax; the temperatures T₁, T₂ calibrate each model (temperature scaling on validation data), the weights were chosen on validation photographs only. V6 result: **+1.7 points** over ViT alone (CI 0.8–2.7). V7 adds **centre-crop views** (each model is also shown a 85 % and a 70 % centre crop, because leaves are often small or off-centre in real photographs): **+2.1 more points** (CI +1.1 to +3.1), 78.2 → **80.25 %**, with the confirmation threshold re-fitted by the unchanged V6 rule and false confirmations not worse.
*Honest qualification:* with the V6 views, fusion was 3 points **below** ViT alone on the two collections never seen in training (DigiGreen, PlantDoc test); with the crop views it equals ViT alone there (70.9 % vs 70.6 %: +0.3 points, i.e. one photograph of 289; CI −3.5 to +4.2), not better. The weights were not retuned because choosing them on that set would be tuning on development data; a new sealed set is needed.

## How are the 36 classes predicted?
Both models have a 36-way output in the **same fixed order** (`ml/data/class_mapping.json`; verified for every checkpoint by `ml/reports/v7/verify_class_scope.py`). The photograph is resized whole to 224 × 224 (EXIF orientation applied), the model's logits and the mirror image's logits are averaged, temperature-scaled, fused, and the arg-max is the candidate. Apple scab, Apple black rot and "background" are **not** classes.

## What do Confirmed / Probable / Uncertain / Possibly unsupported / Unsuitable mean?
* **Confirmed**: quality and plant checks pass, fused confidence ≥ 0.9481 (fitted on validation data by a rule fixed in V6: ≥ 95 % precision there, ≤ 5 % confirmations of unsupported photographs; it was 0.9514 before the crop views changed the score distribution), and two veto-only safety gates agree. 16.1 % of development photographs; 98.4 % correct. Only here are treatment and prevention shown.
* **Probable** (new in V7): both models name the same class and the fused confidence is 50–95 %. 24.1 % of photographs, 88.1 % correct, accuracy differs by crop → a *lead*, no treatment plan.
* **Uncertain**: the models disagree or confidence is low; the right class is in the top 3 for 93 %.
* **Possibly unsupported crop / photo style**: confident but withheld by a safety check. A *caution*: 97 % of in-scope photographs that reach it were actually predicted correctly; the project **cannot** reliably detect unsupported plants (AUC 0.84, needed 0.85).
* **Unsuitable image**: too blurry / dark / small, or no plant: no diagnosis.

## What does RAG do?
Retrieval-Augmented Generation here has **no generation**: a question is understood (crop, disease, section, typo repair, follow-up context), the right section of the 36-document knowledge base is retrieved (TF-IDF within the scope, BGE-small + Qdrant for the evidence next to a prediction) and returned **verbatim with its document and section**. Prices, losses, forecasts, legal status, brands, dosages, invented citations and diseases outside the 36 classes are refused. V7: ordinary questions 78 → 97 % on the final set (H12, n = 37, CI 86–99.5), refusals 84 → 100 %, every citation valid. Caveat: the sets share failure families with the fixes; free paraphrase remains the weak spot.

## What do Grad-CAM and attention rollout show?
* **Attention rollout (ViT)**: multiplies the attention matrices of all layers (plus the residual connection) to trace which patches fed the class token — where the model's attention concentrated.
* **Grad-CAM (MobileNetV2)**: weights the last convolutional maps by the gradient of the decided class score — regions that raised that class's score; coarse (7 × 7).
* Neither is a lesion detector or proof of a diagnosis (a map can peak on a stem). They are never fused or averaged.

## How is image quality checked?
Before analysis (`POST /api/image/quality`, ≈ 10 ms, no model): resolution, blur and darkness **block** (existing thresholds); one signal **warns** (very high sharpness / grain: 63 % vs 79 % accuracy); other things are **tips** because development data did not show they reduce accuracy (glare, clutter, several leaves). Then CLIP zero-shot checks that a plant is present. Honest finding: the blocking checks are conservative — 5 % of ordinary photographs (mostly "too dark") and 27 % of lightly blurred ones are declined — and the advice now says so. Several-leaf detection is **not** supported.

## How is accuracy evaluated?
* Laboratory test (PlantVillage, 9,645 images): 99.78 % / 99.73 % for the *original* laboratory-trained models — in-distribution, says little about the field. After real-photograph fine-tuning the served models score 98.9 % / 98.3 % on PlantVillage validation images. The same original models scored 43.1 % / 19.5 % on an earlier 2,345-photograph real set (a different set, later flagged by a correction notice): the laboratory-to-field gap, shown on slide 12.
* Real-photograph **development set** (2,263 photographs, 32 classes): ViT 76.4 %, MobileNetV2 70.9 %, fusion 78.2 % (V6 views) → **80.25 % (CI 78.6–81.8), macro-F1 77.5 (served, crop views)**; by collection: 79.4 % on held-out images of collections seen in training, 70.9 % on two never seen. Reported with per-class precision / recall / F1 and confusion matrices.
* **Confirmed-only accuracy (98.4 %) and coverage (16.1 %) are reported next to overall accuracy and never merged.**
* Robustness: 18 synthetic camera degradations of the real photographs (largest losses: strong blur −23, leaf at 60 % of the frame −11, over-exposure −9 points, measured on the V6 fusion before the crop views; confident-and-wrong stays ≤ 0.6 % of photographs).
* The **sealed set** was opened once (2026-11-15) and never reused; leakage is controlled by hashes, CLIP near-duplicate families and held-out collections.

## What was tried in V7, and what was NOT adopted?
Diagnosis first (domain shift, not label noise or class imbalance; one source — PlantPathology 2021 apple photographs — causes the biggest single confusion). E2 five-tier display: adopted. E3 centre-crop test-time views: **adopted** (+2.1 points, passed every pre-declared accuracy and safety criterion). E4 "unsupported crop" detector: not adopted (rule not met). E5 targeted photographic augmentation (zoom-out + exposure, one epoch): **not adopted** — it recovered only 1–2 of the 11 points lost to zoom-out, 1 of 9 to over-exposure and 2 of 5 to darkness (rule: ≥ 3 points). Earlier (V5/V6) controlled training experiments (stronger augmentation, class balancing, one-cycle schedule, regularisation, more seeds) gave no demonstrated gain; a change was adopted only if it passed a rule fixed in advance.

## What are the limitations? (say these first if asked)
1. **90 % real-world accuracy is not reached**: ≈ 80 % on the development set, ≈ 71 % on never-seen collections; no independent real-world test set exists.
2. Only ≈ 16 % of photographs are confirmed; most end Probable or Uncertain.
3. Distance (leaf small in the frame), strong blur and over-exposure hurt most; look-alike healthy leaves of different crops are the biggest error source.
4. Unsupported plants / conditions cannot be reliably detected: 0.62 % of unsupported-crop photographs and 2.7 % of unsupported-condition photographs are still falsely confirmed.
5. The knowledge base is project-authored, not reviewed by an agronomist (5 claims disagree with external pages); the assistant gives no dosages by design.
6. No test on a physical phone or webcam; no several-leaf detection.
7. Class coverage on real photographs: 32 of 36 classes in the development set (4 absent: Grape Esca, Grape leaf blight, Peach bacterial spot, Tomato spider mites), 2 more with fewer than 20 photographs.

## One-line answers to likely traps
* *"Is 99.78 % your accuracy?"* — That is the clean laboratory test; on real photographs it is ≈ 80 % (≈ 71 % on collections never seen).
* *"Why not just report 92 %?"* — That sealed-set number covered 3 grape classes only (Black rot recall 61 %), and the set is consumed.
* *"The result page prints 92.1 % — is that your accuracy?"* — No, and the page says so: the 92.1 % sits in a dashed box headed "Historical result — grape only (3 of 36 classes). Not Plantify's overall accuracy." It is the earlier single-model version (ViT-B/16 alone) on the sealed set, which could only evaluate Grape black rot, esca and healthy; it was opened once on 2026-11-15 and is consumed. The current system's figures are 80.25 % (development) and 70.9 % (never-seen collections).
* *"Does the attention map prove the diagnosis?"* — No.
* *"Is fusion always better than ViT alone?"* — Not demonstrably: on never-seen collections it only equals ViT (MobileNetV2 is weak there). The weights were fitted on same-collection validation photographs; we report it rather than tune on the development set.
* *"Is 80.25 % your test accuracy?"* — No. It is the accuracy on the 2,263-photograph development set, which was looked at during development. The only independent test (sealed, 3 grape classes) was opened once and is consumed. The least optimistic number I have is 70.9 % on 289 photographs from two collections never seen in training.
* *"Why did you not retrain on the extra Mendeley archives?"* — Audited image by image: one archive is a subset of the other, 64 % is already in the project (including test partitions), augmented copies cannot be traced by file name (leakage into test), and the new images are laboratory-style. No field photographs, so no measurable benefit and a leakage risk.
* *"Did you test it on a phone or a webcam?"* — Not on real hardware: only headless Edge with an emulated camera. The manual checklist (`V7_FINAL_CHECKLIST.md`) lists what a human still has to do.
* *"Why is only 16 % of the output 'Confirmed'?"* — The confirmation rule demands ≥ 95 % precision on validation data plus two veto gates; the price of 98.4 % precision is coverage. Probable (24.1 % at 88.1 %) is the middle tier; everything else is Uncertain, Possibly unsupported or Unsuitable.
* *"What would you do with more time?"* — A new sealed set of expert-labelled photographs from ≥ 2 farms and several phones, then re-fit the fusion weights on never-seen collections; an agronomist review of the knowledge base.
* *"Can it detect a crop it was not trained on?"* — Not reliably (AUC 0.84); it usually ends Uncertain or Unsuitable, and a confirmation of such a photograph is rare (0.62 % of 962 unsupported-crop photographs) but possible.


---

## Master-pass additions (17 November 2026, evening) — questions the redesign and the audits make likely

**"Where exactly is the RAG? Is there an LLM?"** — *There is no language model. Plantify's RAG is extractive: it retrieves knowledge-base passages and shows them verbatim with document and section, so nothing can be invented. Two paths exist: the result page retrieves from a Qdrant vector database (BGE-small text embeddings, filtered by the predicted class and section), and the assistant uses TF-IDF with rules, using the embeddings only to refuse out-of-scope questions. I audited both (`V7_RAG_IMPLEMENTATION_AUDIT.md`) and I say plainly that the assistant does not use Qdrant.*

**"The ViT says 94.3 % but its own rule says ≥ 96.5 % is met — which is it?"** — *Two different scores. 94.3 % is the raw softmax; the rule is checked on the temperature-calibrated score, 98.7 %. The table now shows both. The decision itself uses neither: it uses the fused score of both models (98.4 %) against 94.8 %.* (Numbers are those of the strawberry demo photograph.)

**"Is 80 % your test accuracy?"** — *No. It is a development-set accuracy (2,263 real photographs; "not independent"), because the set influenced the thresholds and fusion weights. On two collections never trained on (289 photographs) it is 70.9 %. I have no independent test of the current system.*

**"Why does the Models page show 36.7 %?"** — *That is an earlier baseline: the laboratory-trained ViT before any real-world fine-tuning, measured on 15 November. The page now says so and shows the current development figures first.*

**"Why can't I reopen a past result in History?"** — *By design photographs and full results are never stored, only the predicted label; the row offers "Ask the assistant" instead.*

**"Is this real-time / does it monitor my field?"** — *No. It analyses one uploaded or captured photograph per request (about 0.3 s warm, about 15 s for the first analysis after start-up). There is no continuous monitoring, no sensor data and no webcam test yet.*

**"What did you change in the models?"** — *Nothing. Checkpoints, thresholds, fusion weights and tiers are byte-identical to the baseline (hash list in `V7_FINAL_TEST_RESULTS.md`). The only behaviour-neutral change is a faster, cached evidence retrieval, verified to give identical passages.*

**"What would you do to reach 90 %?"** — *Get an independent, expert-labelled test set first (so the number means something), audit labels of the weakest classes, then add field photographs for the largest error cell (apple healthy → cherry healthy, 59 photographs) — all in `V7_MODEL_IMPROVEMENT_REPORT.md`. I will not claim 90 % until a new independent set shows it.*
