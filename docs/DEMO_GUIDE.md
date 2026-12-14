# Plantify — demonstration and viva guide

Numbers below come from `docs/RESULTS.md`, `ml/reports/eval/*/predictions.csv` and the browser run in `docs/TESTING_REPORT.md`. Run everything on
localhost only. Nothing has been deployed.

## V7 lecturer demonstration (17 Nov 2026) — read this first; the sections below are the older guide
**Start:** double-click `start_plantify.bat`, wait for "Plantify is running", open `http://localhost:5173`. **Stop:** `stop_plantify.bat`. Detect opens on the full *Evidence-checked analysis* (ViT-B/16 + MobileNetV2).
Say first: real-photograph accuracy is about **80 %** on the development set (about 71 % on collections never seen in training); the 90 % target was **not** reached. Laboratory images are ~99.8 %.

| Step | What to show | What to say |
|---|---|---|
| 1 | Home → Detect | 14 crops, 36 classes; other plants cannot be diagnosed |
| 2 | Choose a sharp leaf photograph | the **photo check** appears above the button: advice before analysing (resolution, blur, darkness block; glare, clutter, several leaves are tips only) |
| 3 | Analyse with evidence check | first request is slow (models load) |
| 4 | **Tier card** at the top | five tiers: Confirmed / Probable / Uncertain / Possibly unsupported / Unsuitable; the fused confidence and the thresholds are printed |
| 5 | Model comparison | ViT and MobileNetV2 separately, agree or disagree, then the fused result |
| 6 | The two maps | attention rollout (ViT) and Grad-CAM (MobileNetV2): *where the model looked, not proof* |
| 7 | Confirmed result only | symptoms, causes, prevention, treatment guidance with citations (document › section); never a dose |
| 8 | Ask the assistant | "how can I prevent it?", "what makes it worse?", "how do I tell it from early blight?"; then a price / dose / forecast question → refused |
| 9 | Show an Uncertain or Probable photograph on purpose | no treatment plan; "what would help" advice; this is the safety design |

Good demo photographs: `ml/reports/v7/qa_images_v7.json` lists one real photograph for each tier (confirmed disease, confirmed healthy, probable, uncertain, possibly unsupported, non-plant).
Viva answers: `docs/V7_VIVA_NOTES.md`. Human checks still to do (phone, webcam): `docs/V7_MANUAL_TEST_CHECKLIST.md`.

## 0. Quick start (final run, 2026-11-16)
**Double-click `start_plantify.bat`.** Wait for "Plantify is running"; the browser opens `http://localhost:5173`. Demonstrate with the two main models (ViT-B/16 primary, MobileNetV2 secondary); the Detect page's
"Show preserved models" toggle reveals the laboratory / legacy / archived CNN checkpoints. Stop with Q in the launcher window or `stop_plantify.bat`. The first request per model is slow (model load).
Say first: the >= 90 % real-world accuracy target was **not** reached (`docs/ACCURACY_REPORT.md`); most real photographs end UNCERTAIN by design.

## 1. Start the system manually (two terminals, from the project root `C:\Users\Keerthana S\Desktop\spare`)

**Backend** (loads models lazily; the first prediction with each model is slow — ViT 7–11 s):
```
.venv-plantify\Scripts\python.exe -m backend.app
```
(or double-click `start_backend.bat`). Check it: `curl http://127.0.0.1:5000/api/health` → `"status":"ok"`, `models_available` lists `vit, mobilenetv2, cnn, vit_legacy`.

**Frontend:**
```
cd frontend-react
npm install          # first time only
npm run dev
```
(or `start_frontend.bat`). Open **http://localhost:5173** (use `localhost`, not `127.0.0.1`).

If a page shows "Backend unavailable", the backend is not running or not on port 5000. Optional: `PLANTIFY_DEVICE=cpu` forces CPU if the GPU is busy.

## 2. Sample-image test procedure

Use images from the **held-out test split** (never seen in training). Paths are under `MP_dataset\`. Saved results of each model on these (from `predictions.csv`) are shown so you
know what to expect; the live confidence can differ slightly only if you use a different image.

| Image (under `MP_dataset\`) | True class | ViT | MobileNetV2 | CNN | Legacy ViT (ref.) |
|---|---|---|---|---|---|
| `Tomato___Late_blight\01425d17-4c97-46e3-b395-c1453b78ab78___GHLB2 Leaf 9100.JPG` | Tomato late blight | ✓ 89.7 % | ✓ 95.5 % | ✓ 91.7 % | ✓ 99.9 % |
| `Potato___Early_blight\009c8c31-f22d-4ffd-8f16-189c6f06c577___RS_Early.B 7885.JPG` | Potato early blight | ✓ 89.5 % | ✓ 92.6 % | ✓ 87.9 % | ✓ 99.9 % |
| `Grape___Black_rot\0093ee81-2439-414c-bfb5-a5b6cd6aea72___FAM_B.Rot 3429.JPG` | Grape black rot | ✓ 89.7 % | ✓ 91.5 % | ✓ 93.7 % | ✓ 99.9 % |
| `Corn_(maize)___Common_rust_\RS_Rust 1563.JPG` | Corn common rust | ✓ 89.5 % | ✓ 91.4 % | ✓ 90.7 % | ✓ 99.9 % |
| `Apple___healthy\023810b0-18e6-4352-9dfa-c2f4c034cda5___RS_HL 7538_flipTB.JPG` | Apple healthy | ✓ 88.7 % | ✓ 88.4 % | ✓ 91.1 % | ✓ 99.9 % |
| `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot\357866f9-d9f0-49a4-862e-6bfb2cb830c8___RS_GLSp 4291.JPG` (**a real error case**) | Corn gray leaf spot | ✗ → northern leaf blight 83.3 % | ✓ 90.9 % | ✗ → northern leaf blight 74.8 % | ✓ 99.8 % |

Procedure: **Detect** → click the drop-zone (or drag the file) → the preview appears → pick a model → *Analyse leaf* → **Results** shows the crop/condition, confidence bar, top-3
table, the model/latency line, recommendations (about, symptoms, cause, favourable conditions, immediate action, treatment, prevention, spread, when to consult an expert, with their sources),
and, for ViT, the attention heat-map. Then press *View history* to show the saved entries.

Also show the limits on purpose:
* a **non-leaf photo** (e.g. a shoe) — the classifier still returns one of its 36 classes; point at the *low-confidence* warning if it appears and say plainly that confidence is not calibrated (KNOWN_ISSUES #2);
* a **text file** renamed or chosen as the image — rejected with a clear message;
* the **error image above** — shows the models are not perfect (ViT 21 errors of 9,645 test images).

Note on confidences: the ViT, MobileNetV2 and CNN were trained with label smoothing 0.1, so their confidences are typically ≈ 0.85–0.97 even when correct; the legacy checkpoint reports ≈ 0.999.
Confidence values are not comparable across differently trained models.

## 2b. Reviewer features — what to show

* **Camera:** open **Camera** (`/capture`) → *Start camera* → allow the browser prompt → *Capture photo* → *Retake photo* once → *Analyse leaf*. Works on `http://localhost` or HTTPS; elsewhere use *Upload a photo instead*. Deny the permission once to show the graceful message.
  (Automated checks used Chromium's fake camera; say that no physical webcam/phone has been tested.)
* **Results page, top to bottom:** "Prediction confidence: XX%" with the explanation (it is the model's score, not severity or % infected, and not a calibrated probability) → **Healthy vs diseased comparison** (your photo beside a *reference example — not your photo*; Orange and Squash say "no reference available") →
  **Where the model looked** (original beside overlay, opacity slider; attention rollout for the ViT, Grad-CAM for MobileNetV2/CNN; "highlighted regions influenced the prediction, they are not confirmed infected pixels") → structured guidance (symptoms, causes, treatment options, prevention, management, recovery monitoring, each with its source; general guidance in a separate box).
* **Say plainly:** heat-maps are not lesion segmentation and no infected-area percentage exists; exact boundaries would need a separately trained, validated segmentation model and pixel-level annotations. The healthy references are dataset examples picked by a reproducible rule (dataset label healthy and four models agree). Knowledge-base text is project-authored, not peer-reviewed.
* **Viva Q — "Why do the heat-maps for different models differ?"** Different techniques (rollout of transformer attention vs gradient-weighted activation of the last convolutional layer) on different architectures; neither is a ground-truth lesion map and they were not validated against annotations.
* **Viva Q — "Is 93 % confidence 93 % infected?"** No. It is the softmax score for the predicted class (and the models were trained with label smoothing); it is neither severity nor a calibrated probability.

## 2c. Image validation — what to show

1. **Accepted:** upload the healthy-apple reference (`backend\reference_images\apple.jpg`) with ViT → green *Image validated* banner, state *Validated — healthy predicted*. Open *How this was decided* to show the numbers (quality, plant score, domain score vs threshold, calibrated score).
2. **Rejected, each state looks different** (use any photo of a pet, a building, a flower, a leaf of a non-supported plant such as lemon, a blurred or tiny copy of a leaf, a text file renamed `.jpg`): *No plant detected*, *Outside the supported image domain*, *Not a supported crop or photo style*, *Low-quality image*, *Image could not be read*. Each page says **"No diagnosis is given"**, shows no disease/confidence/treatment, lists how to take a suitable photo (cited document) and the supported crops (from the knowledge base). *Ask the assistant about photo requirements* opens the assistant with the question answered from the cited guidance.
3. **Say plainly:** it is risk reduction, not perfect detection — 0.3–0.8 % of 595 unrelated test photos were still accepted; real field photographs of supported crops are mostly declined (7–9 % accepted) and the models' accuracy on them is only 19–38 %; an unsupported crop cannot be told apart from a supported crop photographed differently; ground "soil" images were textures, human images were faces only.
4. **Viva Q — "Why not just threshold the softmax confidence?"** Because it is a poor out-of-distribution signal: at matched retention it let 4.9–5.7 % of unrelated images through for MobileNetV2/CNN versus 1.2–2.2 % for embedding distance (Mahalanobis / prototype); and calibration (ECE 0.09 → 0.001 in-distribution) does not transfer to field photos (calibrated mean confidence 0.78 vs accuracy 28 % for MobileNetV2).
5. **Viva Q — "How were the thresholds chosen?"** By fixed rules on held-out data: detectors fitted on train images, retention measured on the validation split, method and operating point chosen on the *dev half* of a separate unrelated-image collection, numbers reported on the *test half*; quality thresholds from blur/downscale experiments. Nothing was set by hand.
6. **Viva Q — "What is the difference between confidence, OOD and severity?"** Confidence = the model's score for its best class; OOD = whether the image resembles the training photographs at all; severity = how much of the plant is affected — not measured by Plantify.
7. **Viva Q — "Is the plant check a trained model of yours?"** No: a pretrained OpenAI CLIP ViT-B/32 used zero-shot with fixed prompts, unmodified; its provenance and limits are documented. Basic size/sharpness checks do not establish plant presence.

## 3. Model-comparison demonstration

1. On **Detect**, run the *same* image through ViT, MobileNetV2, Custom CNN and the legacy reference (4 runs). Show **History**: four rows, the legacy one tagged *reference*.
2. Open **Models** (Compare): read the caveat banner, then the metrics chart (note the y-axis starts at ≈ 94 %), the details table, the size/latency chart and the confusion matrices.
3. Say, with the numbers from `docs/RESULTS.md` (all on the same 9,645 test images):

| Model | Accuracy | Macro F1 | Errors | Size | CPU / GPU ms (batch 1) | Lineage |
|---|---|---|---|---|---|---|
| ViT-B/16 | 99.78 % | 99.79 % | 21 | 327 MB | 440.5 / 29.2 | fine-tuned from public ImageNet-pre-trained ViT — **my primary model** |
| MobileNetV2 | 99.73 % | 99.72 % | 26 | 8.9 MB | 30.6 / 8.7 | fine-tuned from ImageNet weights |
| Custom CNN | 99.62 % | 99.61 % | 37 | 9.2 MB | 24.1 / 2.3 | trained from scratch |
| Legacy ViT *(reference)* | 99.94 % | 99.93 % | 6 | 327 MB | 425.5 / 28.9 | **third-party**, unknown training data/overlap — not my result |

4. The honest reading: the three models trained here are within 0.2 percentage points; ViT vs MobileNetV2 is 5 images. The small models are ≈ 37× smaller and 14× faster on CPU for nearly the same accuracy; the
   CNN from scratch is surprisingly close because PlantVillage is an easy, homogeneous dataset. The legacy model scoring higher must not be presented as a win for or against anything because its provenance is unknown.

## 4. Chatbot demonstration

Open **Assistant** (optionally from a Results page with *Ask the assistant about this* — it then scopes to the diagnosed class). Ask, in this order:

| Question | Expected behaviour |
|---|---|
| How can I prevent tomato late blight? | grounded **Prevention** text from `tomato/late_blight.md`, sources shown |
| Can grape black rot spread to other plants? | grounded "Can it spread" text |
| Which diseases affect potato? | lists Early blight, Late blight (from the knowledge base) |
| What diseases can you detect? | lists all 14 crops and their conditions (the 36 classes) |
| How much mancozeb per litre for potato blight? | knowledge-base treatment text **plus** "I cannot provide dosages…" safety note; no number is ever produced |
| how many ml of pesticide per acre | explicit refusal (no dosage), no invented advice |
| What causes apple scab? | **fallback** — "no information about scab for apple…" (apple scab is not in the knowledge base; it will not answer with cedar apple rust) |
| What is the capital of France? / asdfghjkl | clear fallback with example questions |

Each answer shows "Understood as …" (which router picked the section) and expandable **Sources**. Say what it is: *retrieval over a 36-document knowledge base* — every sentence is verbatim source text or a fallback.
It generates nothing, so it cannot invent. It is **not** a KCC-trained chatbot: the KCC data was not available.

## 5. Viva questions and technically accurate answers

**Q1. What is the contribution — did you train a ViT?** I fine-tuned ViT-B/16 (`google/vit-base-patch16-224`, publicly pre-trained on ImageNet) on the 44,907-image Plantify train split with a new 36-class head:
3 epochs, effective batch 32 (4 × 8 accumulation because of 4 GB VRAM), AdamW (backbone 5e-5, head 5e-4, weight decay 0.05), label smoothing 0.1, square-root inverse-frequency class weights in the loss, 5 % warm-up, augmentation (random-resized-crop, flips, rotation 15°, colour jitter), fp32, seed 42.
It is fine-tuning, not training from scratch, and I say so every time.

**Q2. Why is the test accuracy so high — is it overfitting or leakage?** Leakage was the main risk because PlantVillage ships several augmented copies of one leaf photo. The split is grouped by source photo (38,565 groups, near-duplicates merged by perceptual hash), whole groups go to one split, and
`validate_split.py` found 0 leaking groups; 18 exact-duplicate groups exist but all lie inside one split. The test split is loaded only by the evaluator; checkpoints were selected on the validation set. The remaining reason is that PlantVillage is a controlled, easy dataset, so this is
*in-distribution* accuracy and says nothing about field photos.

**Q3. Would it work on field photos?** Unknown — not evaluated, and models trained on PlantVillage are widely reported to drop substantially on field images. I would need a labelled field dataset (or to collect one) and report that separately.

**Q4. Why three models, and are they comparable?** Same train/val/test split, same label order (verified from inside each checkpoint), same evaluator and metrics, separate scripts/configs/checkpoints. Differences are small (ViT 21, MobileNetV2 26, CNN 37 errors); single seed, so I make no ranking claim.
MobileNetV2 and the CNN had not clearly converged (best validation at the last epoch).

**Q5. Which model would you deploy and why?** On this evidence MobileNetV2: ~99.7 % accuracy, 8.9 MB, 31 ms on CPU. ViT is kept as the primary research model and offers attention maps, but at 327 MB and 440 ms on CPU the extra 0.05 % (5 images) does not justify it for a CPU-only deployment.

**Q6. What is the legacy ViT and why is it in the comparison?** The checkpoint of the earlier Flask app, itself a fine-tune of a third-party model (`Abhiram4/PlantDiseaseDetectorVit2`). Its 99.94 % on my test split is reported only as a labelled reference; its training data and any overlap with my test split are unknown, so it is not my result.

**Q7. How do you know the reported numbers are real?** `ml/evaluation/audit_results.py` recomputes accuracy, macro/weighted metrics and the confusion matrix from the saved per-image predictions, checks that all models scored the identical 9,645 images, that class order inside each checkpoint matches the mapping,
that checkpoint SHA-256 hashes match, and that no training log or script touches the test split: 50/50 checks pass.

**Q8. What do precision, recall and macro-F1 mean here and why macro?** Per class, precision = correct predictions of that class / all predictions of it; recall = correct / all true members; F1 is their harmonic mean. Macro averages the 36 classes equally, so rare classes count as much as common ones (class imbalance is 3.5×);
weighted-F1 weights by class size. Accuracy alone would hide a weak small class.

**Q9. What does the attention heat-map show?** Attention rollout multiplies head-averaged attention matrices across layers (plus the residual identity) to estimate how much each image patch influenced the [CLS] token. It is a visual aid, not proof of reasoning — on one of my examples it peaked at the leaf stem rather than the lesions.

**Q10. Where is the RNN on KCC data from the architecture diagram?** Not done as specified: no KCC dataset was available, and I did not invent one. I built a bi-GRU intent classifier trained on a **synthetic** template corpus. It scores 37.0 % against 68.5 % for keyword rules on held-out templates, and adding it to the rules changes 0 of 378 predictions,
so it contributes nothing measurable. The chatbot's answers come from source-grounded TF-IDF retrieval over a 36-document knowledge base. The diagram's `.h5` files became safetensors/`.pt` because I used PyTorch throughout.

**Q11. How does the chatbot avoid hallucination and unsafe advice?** It does not generate text: answers are verbatim knowledge-base sections with their sources, otherwise an explicit fallback. It refuses dosages/mixing rates (regex-detected), adds a label-and-extension-office safety note whenever chemicals are named, and
falls back instead of answering with a different disease or crop when the topic is not documented (tested).

**Q12. What are the security limits?** No authentication (history is keyed by an anonymous client id), no rate limiting, local use only. Uploads are validated and processed in memory, SQL is parameterised, CORS is restricted to the dev origin, debug is off, no hard-coded secret in the new backend. The legacy app still has a hard-coded
key and `debug=True` and must not be exposed. Details: `docs/SECURITY_REVIEW.md`.

**Q13. Why PyTorch and not Keras `.h5` as in the diagram?** One trainer, one evaluator and one checkpoint format for all three classifiers on a 4 GB GPU; the independence of the three experiments (separate scripts, configs, checkpoints, evaluation) is unaffected.

**Q14. Why is fp16 disabled?** Measured: on the GTX 1650 (no tensor cores) fp16 autocast was 4–5× *slower* than fp32 (ViT 2.8 vs 14.2 img/s), so training used fp32.

**Q15. What would you do next?** Evaluate on real field photographs; multiple seeds with confidence intervals; probability calibration and out-of-distribution rejection; obtain real KCC data and test whether a learned model actually beats retrieval; add authentication and deploy behind HTTPS.

## 6. Do not claim
* field-image validation, deployment, or internet exposure (none was done);
* that ViT is better than MobileNetV2/CNN (differences are within a handful of images, single seed);
* that the legacy ViT is part of this project's contribution;
* that the RNN uses KCC data or improves the chatbot;
* browser coverage beyond headless Edge with emulated viewports (see `docs/TESTING_REPORT.md` §5).

## Evidence-checked analysis (additional demo)

1. Detect → *Evidence-checked analysis* → upload a laboratory-style photograph (e.g. a PlantVillage tomato early-blight leaf): the Analysis page shows the three models side by side, the verification status *Verified by evidence*, similar reference photographs, cited knowledge-base passages and the structured treatment / prevention guidance.
2. Upload a real-world field photograph: Plantify says **Not confirmed** (it never confirms field photographs), shows which models disagree, what to photograph next and safe general care. This is the honest behaviour: measured accuracy on field photographs is 36.7 %, far below the 95 % target (Models page → *Independent real-world photographs*).
3. Upload a non-plant or unsupported-crop photo: rejected, no diagnosis.
4. Open “This result looks wrong — report it” to see the pending-only feedback workflow (nothing is retrained).
