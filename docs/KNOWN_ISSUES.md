# Known issues and limitations

> **Superseded for the current state by [`V7_KNOWN_LIMITATIONS.md`](V7_KNOWN_LIMITATIONS.md) (17 Nov 2026).** This file is the older, first-pass list and is kept for the record; several items (laboratory-only data, no field evaluation, three-model workflow) no longer describe the system.


Honest list; last revised after the final QA pass (2026-11-14). "Verified" = observed in a run in this session.

## Scientific limitations
1. **Lab-condition data only.** All training, validation and test images are PlantVillage-style (single leaf, uniform background).
   The 99.6–99.8 % test accuracies in `docs/RESULTS.md` are *in-distribution* numbers and do **not** imply comparable accuracy on
   photographs taken in the field. **No field-photo evaluation has been done**, and no labelled field dataset exists in the project.
2. **No out-of-distribution rejection.** The classifier always returns one of the 36 classes, even for a non-leaf or an unseen
   crop/disease (e.g. apple scab is not a class). The API flags `low_confidence` below a threshold (default 0.60,
   `PLANTIFY_LOW_CONFIDENCE`), but softmax confidence is not calibrated and can be high on irrelevant images.
3. **Single seed, single split, no confidence intervals.** Each model was trained once (seed 42). The three models differ by 0.1–0.2
   percentage points (ViT 21, MobileNetV2 26, CNN 37 errors of 9,645); the ViT-vs-MobileNetV2 gap is 5 images and must not be read as a
   ranking. MobileNetV2 (8 epochs) and the CNN (20 epochs) reached their best validation accuracy at their final epoch, so they had
   not clearly converged; a longer schedule might change the order. ViT was fine-tuned for 3 epochs.
4. **What was trained how.** ViT-B/16: fine-tuned from the public `google/vit-base-patch16-224` (ImageNet-pre-trained). MobileNetV2:
   fine-tuned from torchvision ImageNet weights. Only the custom CNN is trained from scratch. None of these is "trained from scratch"
   except the CNN, and none should be described that way.
5. **The legacy ViT is third-party.** `legacy_flask_app/models/trained_model` is a fine-tune of `Abhiram4/PlantDiseaseDetectorVit2`.
   It scores 99.94 % on this test split (6 errors), higher than the models trained here, but its training data and any overlap with
   this test split are unknown, so that score is not evidence of a better method. It is labelled as a reference model in the API
   (`role: reference`), the Detect, Results, History and Compare pages, and `docs/RESULTS.md`.
6. **Attention rollout is a visual aid, not evidence of lesion-based reasoning.** In the browser check the ViT heat-map for a
   cedar-apple-rust leaf peaked at the leaf stem, not at the lesions. Do not present heat-maps as explanations of *why* the model decided.
7. **Latency numbers** are model-forward-pass only (batch 1, synthetic input, 5 warm-up + 30 timed runs) on one laptop; see
   `docs/RESULTS.md` for the protocol. End-to-end API time is higher; the first request after start-up loads the model
   (ViT 7–11 s observed in the browser runs).

## Assistant
8. **No KCC data → no KCC-trained RNN.** A bi-GRU intent model exists but is trained on a **synthetic** template corpus. On held-out
   templates it scores 37.0 % against 68.5 % for the keyword rules; the deployed combination (rules first, GRU only filling a rule miss)
   changes **0 of 378** predictions, i.e. the GRU currently adds no measurable benefit (`ml/reports/intent_router_audit.json`). It does
   not reject out-of-scope questions (an unused constant that suggested this was removed). Answers always come from source-grounded retrieval.
9. The assistant covers only the 36-document knowledge base (14 crops; blueberry, raspberry and soybean have only a healthy-plant entry).
   It cannot answer general agronomy questions, and it fell back (correctly) for: capital cities, weather, fertiliser advice, prompt-injection
   text, undocumented diseases ("apple scab", "apple black rot"), and pure dosage questions.
10. **Retrieval is lexical** (TF-IDF + keyword intent rules). Paraphrases sharing no words with the knowledge base fall back, and some
    phrasings are mis-routed: e.g. "My tomato leaves have dark rings with a yellow halo, what is it?" is routed to the *Causes* section
    ("what is") and returns causes of tomato diseases rather than identifying one; ambiguous questions such as "How to treat blight"
    (no crop) fall back. Fall-backs are the intended failure mode; the assistant never diagnoses from text.
11. Knowledge-base text has **no literature citations** and is project-authored. Some treatment text names active ingredients
    (chlorothalonil, mancozeb) without rates; the API refuses dosage questions and appends a safety note. Regional product approval is
    outside the system.
12. The fall-back reply for a crop-scoped question quotes the unmatched word stems (e.g. "eat safe"); this is a wording rough edge, not a safety issue.

## Security / engineering
13. **No authentication.** History is partitioned by an anonymous `X-Client-Id` header (a random UUID the browser stores); anyone
    holding the id can read or delete that partition. There is no rate limiting. The app is intended for local or trusted-network use
    and **has not been deployed or exposed to the internet**. See `docs/SECURITY_REVIEW.md`.
14. **Legacy app (`legacy_flask_app/`, untouched by design):** hard-coded `app.secret_key = "your_secret_key"` and `app.run(debug=True)`
    (the Werkzeug debugger allows remote code execution if the port is reachable). Do not run the legacy app on a shared network.
15. **npm audit:** 2 moderate advisories in `react-router` 6.x (open redirect via backslash in `<Link>`/`useNavigate`; SSR hydration
    deserialisation). Plantify navigates only to fixed internal routes and has no SSR, so neither is reachable; the fix is a breaking
    upgrade to v7, deliberately not applied.
16. Backend inference is single-process (Flask `threaded=True`) and loads models lazily. For anything beyond a demo use a WSGI server
    and set `PLANTIFY_SECRET_KEY` with `PLANTIFY_ENV=production`.
17. ViT-B/16 in fp32 needs batch 4 (+ gradient accumulation) on 4 GB; fp16 autocast is 4–5× *slower* on the GTX 1650 (measured), so AMP is off.
18. `ml/vit/vit_explainability.py` creates `./static/generated` at import time (the backend imports it from a scratch dir). It was edited
    once (one line: the identity matrix is now created on the same device as the attention maps); the unmodified original is still
    `legacy_flask_app/vit_explainability.py`.
19. `.venv-1` is broken (dangling `uv` launcher) and unused. The project is not a git repository; `backups/pre_mission_2026-11-14/`
    is the only snapshot. Smoke-test run folders (`ml/*/runs/smoke*`) remain on disk and are not results.
20. The Vite dev server binds to `localhost` (IPv6 on some Windows setups): open `http://localhost:5173`, not `127.0.0.1`.

## Testing limitations
21. **Browser testing** was automated in **headless Microsoft Edge only** (desktop 1280 px, tablet 768 px and phone 375 px *emulated*
    viewports). Not tested: Firefox, Safari, a physical phone, touch gestures, screen readers / full accessibility audit, long-session
    behaviour. Frontend component tests use mocked `fetch`; the browser run used the real backend.
22. API tests use random-weight fixture models (they test software, not prediction quality); prediction quality comes only from the
    held-out evaluation in `docs/RESULTS.md`.

## Reviewer-feedback features (2026-11-14): limitations
23. **Healthy reference images are dataset examples.** One photograph per crop (12 crops), chosen by a deterministic rule from the held-out test split (dataset label healthy + all four evaluated models agree). They are lab-style PlantVillage photographs,
    not certified disease-free plants and not field photographs, so a real field leaf can look quite different from the reference. Orange and Squash have **no** healthy class in the dataset, so no reference is shown for them (the interface says so). The reference images come from the
    test split; they are used for display only and were not used for training or model selection. If a user uploads that very file the comparison shows the same photo twice.
24. **"Visible differences" are knowledge-base text, not an image analysis.** They describe typical symptoms and the healthy appearance in words (project-authored, no literature citations) and are shown verbatim with their source. Nothing is measured on the uploaded photograph.
25. **Heat-maps are not lesion detection.** Attention rollout (ViT) and Grad-CAM (MobileNetV2, CNN) show which regions carried weight for the predicted class. They are **not** confirmed infected pixels, not a segmentation, and no infected-area percentage is produced or can be derived from them.
    Exact lesion boundaries would require a separately trained and validated segmentation model and pixel-level annotations, which do not exist in this project. The maps are coarse (14×14 ViT, 7×7 MobileNetV2, 8×8 CNN grids upsampled) and the two methods are not comparable with each other.
    On the cedar-apple-rust leaf used in the browser checks, the ViT map peaked at the leaf stem and the MobileNetV2 map at the central leaf area; whether any map coincides with lesions was **not evaluated** (no faithfulness test such as deletion/insertion curves, no annotations). The legacy app's "affected regions" boxes are not used.
26. **Prediction confidence is a softmax score**, not a calibrated probability: the three models were trained with label smoothing (so scores are typically 0.85–0.97 even when correct) and no calibration analysis was done. It says nothing about severity or the share of the plant affected; the interface and API say so.
27. **Recovery monitoring has no dedicated source text.** The knowledge base contains no recovery timeline or follow-up schedule, so that field shows the knowledge base's *Warning Signs* with a note saying so. All guidance text is project-authored; "source-labelled" means it is verbatim from the named project document, not from peer-reviewed literature.
    Treatment text names chemical classes/active ingredients where the knowledge base does (flagged with a label-and-extension-office note); no dosages, mixing rates or product recommendations are generated or shown. The nine-part structure is fixed; a class with no stored treatment text shows "Reliable treatment information … is not available" (no such class exists among the 36 today).
28. **Camera capture:** verified with Chromium's fake capture device and with stubs, **not with a physical webcam or phone**, and not in Firefox/Safari/iOS. Browsers only allow `getUserMedia` on `https://` or `http://localhost`; on a LAN address the page falls back to the upload tab or the phone-camera-app button (`capture="environment"`).
    A captured frame is downscaled to ≤ 1600 px on its longest side and sent as JPEG quality 0.92; a blurry or dark capture is predicted like any other image (there is no leaf detector or image-quality check).
29. The ViT explanation request is slower than a plain prediction (a second forward pass with attention outputs); Grad-CAM adds one backward pass. The first request after start-up still loads the model.

## Image validation and OOD handling: limitations
30. **Perfect detection of arbitrary images is not achieved and is not claimed.** Measured on the test halves: 0.0–1.0 % of 595 unrelated photographs were accepted as a diagnosis per model (95 % CI up to ≈2 %), but only the categories listed in `docs/VALIDATION_RESULTS.md` were tested.
    Untested: vehicles, food, indoor scenes, insects, fruit, vegetables, hands / whole bodies (the human category is **faces only**), screenshots, drawings, and deliberately crafted images. Treat the checks as risk reduction, never as a guarantee that a photograph is a supported leaf.
31. **High rejection of real field photographs.** Only 7–9 % of 236 PlantDoc in-the-wild photographs of *supported* crops are accepted, and the classifiers' accuracy on them is 19–38 % (226 photos, class-level cross-dataset matching, so the figure is approximate). This is the first field-photo measurement in the project and it confirms issue #1: PlantVillage-trained models do not generalise to cluttered photographs.
    The validation prevents most confident-but-unreliable diagnoses, at the price of declining most real-world photos. Users must photograph a single leaf, close-up, preferably on a plain background.
32. **`UNSUPPORTED_CROP` cannot be told apart from "supported crop photographed differently"**: both end in the same state and the message says so. The unfamiliar-crop detection was measured on only four crops (blackgram, Aegle marmelos, hog plum, lemon) and may partly reflect photo-style differences (background, camera) rather than crop identity. Lemon resembles the supported Orange class.
33. **The three confidence concepts are separate, and the system measures only two.** Prediction confidence (the model's score) and OOD distance (resemblance to the training photos) are measured; **disease severity is not**. Calibration (temperature scaling) fixes in-distribution scores (ECE ≈ 0.09 → 0.001) but does **not** transfer to different photographs (field photos: calibrated mean confidence 0.76–0.79 vs accuracy 19–37 %).
34. **Plant presence uses a pretrained zero-shot model (CLIP ViT-B/32, OpenAI, unmodified).** It is prompt-dependent, biased by web data, can be fooled, cannot identify the crop, and wrongly flagged 0.8 % of PlantVillage test leaves as non-plant. Basic image checks (size, sharpness) say nothing about plants: a sharp photograph of a building passes them.
35. **Quality thresholds come from synthetic degradations** (Gaussian blur, resizing) of PlantVillage validation images. Real motion blur, noise, exposure and compression were not studied; there is no brightness/exposure check. The block-wise sharpness metric is content-dependent. Mild degradations still lose acceptance (blur σ = 1: 6.7 % flagged and some further rejected by the OOD check).
36. **Operating points are a design choice.** The rule (≤ 5 % dev false acceptance, retention grid 99/98/95/90 %) trades false rejection against false acceptance; the Custom CNN needed 95 % retention and rejects 5.7 % of supported PlantVillage test leaves (ViT 2.6 %, MobileNetV2 3.1 %). The thresholds are fixed per model and not user-adjustable.
37. **Dev/test halves share sources.** The halves are split by image hash, not by source photograph: overlapping 512-px crops of the same ground-texture photograph, several pictures of the same pet, etc. can appear in both. The reported test false-acceptance rates are therefore likely optimistic compared with entirely new sources.
38. **Detectors are bound to one checkpoint each** (SHA-256 in `backend/validation_artifacts/validation_config.json`). Retraining or replacing a model requires re-running `ml/ood/extract_features.py`, `extract_clip.py`, `evaluate_ood.py --write-artifacts`, `quality_study.py` and `evaluate_pipeline.py`; until then validation is reported as "not performed" and predictions are marked unverified. The legacy ViT's detector is a reference-only analogue.
39. **Evaluation images are public datasets stored locally** (`ml/ood/collection/`, `ml/ood/field/`, git-ignored; licenses in the manifests; CelebA is non-commercial research use and contains face portraits of real people). They are not redistributed with the project and must not be used beyond evaluation. The pretrained CLIP weights are a pickle-format file pinned by revision and SHA-256.
40. **Latency / resources:** validation adds a CLIP forward pass and a Mahalanobis computation to each request; the first request loads CLIP (~600 MB) in addition to the classifier. The overhead was not measured end to end. The assistant's photo-guidance document is project-authored system guidance, not agronomic knowledge.

## Image-aware RAG analysis: limitations
41. **The 95 % external-accuracy target was NOT reached.** ViT-B/16 scores 36.7 % (95 % CI 35.4–38.0 %) on 5,175 independent real-world photographs (`docs/FIELD_EVALUATION.md`); MobileNetV2 and the custom CNN are lower. The laboratory accuracy does not transfer.
42. **Real-world photographs are never confirmed.** The real-world verification tier was disabled because no rule reached the 95 % precision target on development data (best: 66.1 %, n=59). Only 0.8 % of supported field photographs end CONFIRMED (90.5 % correct, 38/42); 99.2 % are UNCERTAIN or REJECTED. The false rejection rate of supported field photographs is 56.1 %.
43. **Agreement is not confirmation.** When all three models and the reference photographs agree on a field photograph they are correct 81.4 % (136/167) of the time; this is shown to the user as a measured reliability statement, not as a confirmation.
44. **RAG does not classify.** Retrieval of similar reference photographs is itself only 18–80 % correct on field photographs (dataset dependent) and is used only to verify the model's prediction; no retrieved label ever replaces it.
45. **External label mappings are author-written and unaudited**; web-scraped datasets (PlantDoc, PlantWild) contain label noise and may overlap with backbone pre-training data. Source / plant identity is not recorded, so separation is by dataset and near-duplicate groups.
46. **Small supports.** DigiGreen has 89 supported images, Plant Pathology 2021 only apple rust / healthy, PlantDoc test 163; per-class field results for rare classes are very noisy.
47. **Reference index is small and local** (2,188 photographs, 396 passages). The knowledge base is project-authored without literature citations; “sources” are file + section, not scientific references.
48. **Embedded Qdrant is single-process.** The `backend/rag_store/` directory is locked while the backend runs; run only one backend, and use copies for scripts and tests. Not suitable for multi-worker deployment without moving to a Qdrant server.
49. **Heavier request.** Evidence-checked analysis runs three classifiers, CLIP, a vector search and text retrieval (≈ 0.6–0.8 s per image measured in the browser run on the GTX 1650 after warm-up; the first request loads bge-small and CLIP). Single-model prediction remains the default mode.
50. **Feedback is a collection mechanism only.** Nothing retrains from it; reviewers are command-line users without authentication; the pending cap is per anonymous client id; no deduplication of submissions; stored consented photographs are local files.
51. **Index is bound to the models.** The image-vector space uses the ViT penultimate features; replacing the ViT checkpoint requires rebuilding the index (`python -m ml.rag.build_index`) and re-tuning (`python -m ml.field.tune_policy`).

## Not done
* KCC dataset / a real RNN chatbot; field-photo evaluation; multi-seed runs, hyper-parameter search, calibration.
* Authentication, HTTPS, rate limiting, WSGI/Docker deployment, public deployment.

## Resolved during the final QA pass (kept for the record)
* ViT attention heat-map failed on GPU (`RuntimeError: ... cuda:0 and cpu`) — fixed; verified in the browser.
* Model-comparison page overflowed horizontally on phones/tablets (reference table) — fixed; verified at 375 and 768 px.
* Compare page lacked a PlantVillage-only caveat; Results page lacked a reference-model notice; History showed raw model keys — fixed.
* Chatbot returned the closest-looking entry for undocumented topics ("apple scab" → cedar apple rust) and substituted another crop's
  disease ("apple black rot" → grape black rot) — now falls back; coverage questions ("what diseases can you detect?") are answered from the KB.
* Inference-time `torch.load(..., weights_only=False)` (pickle code execution if a checkpoint were replaced) → `weights_only=True`.
* Pixel-bomb guard only warned between 1× and 2× the limit → explicit check; stored upload filenames are sanitised; security headers added.
* The post-ViT pipeline watcher matched its own process and never started the next stage; fixed (see `docs/TESTING_REPORT.md`).


## Final run (2026-11-16, evening) — additions
52. **Missing-information questions are still sometimes answered** (e.g. "market price of tomatoes affected by early blight" returns the Causes section); 8/12 refused on the last held-out set.
53. **Healthy apple photographs are the largest single ViT v3 confusion** (75 development photographs predicted as healthy cherry); CONFIRMED coverage stays low by design.
54. **Archived CNN** has no unsupported-image gates (unchanged) — it is hidden from the main workflow, not removed.
55. **Browser tests exercised only headless Edge**; the `Show preserved models` toggle hides the lab / legacy / CNN models by default.
56. **The five knowledge-base disagreements remain** (`docs/KB_DISAGREEMENT_INVESTIGATION.md`); second-round evidence is summary-level.
57. **Launcher:** the dev server (Vite) is used, not a production build; closing the launcher window without Q / Ctrl+C leaves the processes running — use `stop_plantify.bat`.


## V6 additions
58. Fusion gain is +1.7 points on development data and was fitted on development data; an independent test needs a new sealed set.
59. Assistant paraphrase handling: ordinary questions with unusual wording are answered correctly only about 60 % of the time on fresh sets.
60. The semantic unsupported-topic detector was fitted on 196 in-scope and 26 unsupported development questions; unusual in-scope questions could be refused (dosage / coverage / photo questions are exempt).
61. Multiple-leaf detection is not supported; only a weak hint exists. Glare, darkness and clutter were not found to reduce accuracy and are tips, not checks.
