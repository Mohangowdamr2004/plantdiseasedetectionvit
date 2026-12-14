# Plantify — viva questions and answers

*Answers use only numbers measured in this project (`docs/ACCURACY_REPORT.md` is the authority). Where the honest answer is "not achieved" or "not known", it says so. Dates: first pass 2026-11-15, second pass 2026-11-16.*

## A. The problem and the data

**1. What does Plantify do?**
It takes a photograph of a leaf (upload or camera), checks that it is usable, predicts one of 36 crop/condition classes for 14 crops with three trained models (ViT-B/16, MobileNetV2, a custom CNN), says whether the prediction is **CONFIRMED, UNCERTAIN or REJECTED**, and for a confirmed result shows cited knowledge-base information (symptoms, causes, treatment guidance, prevention). A chatbot answers questions from the same knowledge base.

**2. Why are there three models?**
To compare an attention model (ViT), an efficient CNN (MobileNetV2) and a small model we designed ourselves (custom CNN). ViT v3 is the primary model; the comparison is part of the product (agreement between models is shown), and the project also needed a transparent baseline.

**3. Which datasets were used and why do they matter?**
PlantVillage and a Mendeley set (photographs on a plain laboratory background) for the original training, and web / field photographs (PlantDoc, PlantWild, PlantSeg, PlantPathology-2021, DigiGreen, PlantCity, GVLiD, Portuguese vineyards) for the real-world models. Laboratory photographs are easy; field photographs have clutter, light, angle and look-alike lesions. **Laboratory accuracy (99 %) says almost nothing about field accuracy.**

**4. What was the accuracy on laboratory images and on real-world images?**
Laboratory (PlantVillage test): ViT 99.07 %, MobileNetV2 98.15 %, CNN 96.25 %. The original models on real photographs: 43 % / 20 % / 12 %. After fine-tuning on field photographs (development set, 2,263 images, **not independent**): ViT v3 **76.5 %**, ViT v2+v3 vote **79.1 %**, MobileNetV2 v3 70.9 %, CNN v3 33.3 %.

**5. Did you reach 90 %?**
**No.** Not as a general real-world figure. Macro-F1 is 0.75 (ViT v3). Only 4 of 29 classes with enough images reach F1 ≥ 0.90. On the sealed test set ViT v3 scored 92.1 % but **only over three grape classes**, and one of them (Black rot) has recall 61 %. The 33 other classes could not be evaluated for lack of independent images.

**6. Why can't you just report the 92.1 %?**
Because it covers 3 of 36 classes (all grape), 77 % of those images come from one country's vineyards, and the gain over the previous model came mostly from adding grape training data that the earlier model never had. It is not evidence of robustness to new farms.

**7. What is a "locked" test set and what did you do with it?**
A set sealed before the models were finalised: its image hashes, the policies, the checkpoints and the evaluation code were frozen in `frozen.json`; it was opened **once** (the access log has one entry) and each policy evaluated once. Tests enforce that no training or tuning script can read it. Because it is now used, a new model needs a **new** sealed set.

**8. How did you prevent leakage between train and test?**
Exact duplicates by SHA-256; near-duplicate "families" by CLIP similarity (≥ 0.98, same source or vineyard); whole vineyards held out together; cross-role near-duplicates dropped; the controlled (laboratory) Mendeley images never used as field images; 96 images of uncertain provenance quarantined (kept, never used). A dataset audit found a leak a naive split would have had (the same vineyard in several roles) and tests now prevent it.

## B. Prediction safety

**9. What do CONFIRMED / UNCERTAIN / REJECTED mean?**
REJECTED: the photograph fails a quality check (resolution, sharpness, brightness) or does not look like a plant (zero-shot CLIP). CONFIRMED: not rejected, and the calibrated confidence reaches a threshold τ **and** two safety gates agree. UNCERTAIN: everything else; the user sees "Not confirmed", candidate comparison, what would help, and safe general care — **never** a treatment plan.

**10. How was τ chosen?**
On a validation split only: the smallest calibrated confidence with ≥ 95 % precision there, and with at most 5 % / 2 % of unsupported-crop / unrelated development photographs confirmed. It was not lowered to gain coverage.

**11. What does "calibrated" mean?**
Temperature scaling fitted on validation data so that the softmax score is closer to the real chance of being right. ViT v3's calibration error is 0.046. It is still a score, not a guarantee.

**12. What is the accuracy among CONFIRMED images, and what is the catch?**
97.4 % (299/307) on the development set — **but only 13.6 % of photographs reach CONFIRMED**. On the sealed set it was 97.6 % at 3.2 % coverage. Accuracy, coverage and the share of UNCERTAIN must always be read together; high accuracy on a small confident subset is not overall accuracy.

**13. What happens with a photograph of a crop you don't support, or of a disease you don't have?**
Two different problems. A **different crop** (e.g. a bean leaf) is now caught by two gates — zero-shot CLIP crop agreement and similarity to the training images of the predicted class: on 962 never-seen photographs of unsupported crops the false-CONFIRMED rate fell from 2.2 % to 0.8 %. A **disease we don't have on a crop we do** (apple scab, which has no class) is read as the nearest known class (cedar apple rust): 4.4 % are still falsely CONFIRMED. A closed-set classifier cannot say "none of the above" reliably; that needs more classes or a different design.

**14. Did the gates cost anything?**
Yes: CONFIRMED coverage on supported development photographs fell from 16.7 % to 13.6 %, while accuracy among CONFIRMED rose from 95.5 % to 97.4 %. A looser setting trades the other way (the curve is in `docs/UNSUPPORTED_IMAGE_SAFETY.md`). The operating point was fixed beforehand, not chosen from the test results.

**15. Is the gate result independent?**
The 962-photograph crop test set (9 crops) was never used for training or threshold fitting, and its crop names are deliberately not in the gate's vocabulary, so the crops are unseen — that part is independent. The "unsupported condition" figures come from a set that was inspected, so they are not.

## C. Evaluation honesty

**16. What is a confidence interval here and what does it not cover?**
A 95 % Wilson interval for a proportion assuming independent images. Photographs from the same farm or vineyard are not independent, so the intervals understate the real uncertainty.

**17. Why are the weak classes weak?**
We looked instead of retraining. Gray leaf spot is confused with northern leaf blight (22 of its 28 errors; the model is *more* sure when wrong), tomato leaf spots are confused with each other and recall differs by 20–35 points between sources, grape black rot drops from 92 % (web photographs) to 61 % (Portuguese vineyards). Causes: look-alike lesions, source shift, inconsistent labels in web data. About 1 % of images are stock photographs or figures; only 2.7 % of the development set are confident disagreements with the label, so **label noise cannot explain the gap**.

**18. Why didn't you simply retrain with more data or cleaner labels?**
Because the expected gain is small (a few points at most) and could not be measured honestly: the sealed set is used up and the development set is not independent. A retrain without a way to measure it would only produce a number we could not trust.

**19. What did the earlier 78.5 % really mean?**
A development figure: that set had influenced earlier choices. The honest number for the first model comparison on it is 76.5–79.1 %; we never present it as independent.

## D. RAG and the chatbot

**20. What is RAG in this project?**
Retrieval over a project-authored knowledge base of 36 documents (24 disease, 12 healthy). Retrieval returns **verbatim sections with their source file and section name**; nothing is generated, so the assistant cannot invent a claim — it can only pick the wrong passage.

**21. How is it evaluated?**
Separately from the classifier, with held-out question sets whose facts come from pages that were read in full. On the first fresh set (H3, 30 questions) answer-correctness was **93.3 %**, document recall@1 100 %, citations **100 %** (49/49 verbatim); on a second (H5, 12 questions) 91.7 %. Intervals are wide (the second set's lower bound is 65 %).

**22. What does it get wrong?**
Section selection (83 % / 67 %), and "missing information": when a question asks for a fact the KB does not contain, the old assistant answered with unrelated text (0 of 12 correct); the new check refuses 8 of 12 (67 %). Phonetic misspellings and a few compound words ("seedborne" vs "seed-borne") are not handled.

**23. Is the knowledge-base information correct?**
Not established. We read 27 external extension / university pages in full and compared 23 of the 24 diseases: 10 agree, 8 agree in part, **5 specific claims disagree** (potato early blight rotation 2 vs 3–4 years; common-rust temperature 60–77 vs 60–70 °F; peach bacterial spot spray effectiveness; target-spot rotation 1–2 vs 3 years; cherry powdery mildew overwintering and species name). Tomato early blight could not be read at all, most diseases rest on one or two pages, and **no agronomist has reviewed anything**. The KB carries no pesticide dosages by design.

**24. Why no dosages?**
Unsupported numbers can harm crops and people; product choice and rates must follow the label and local advice. The assistant refuses dosage questions (3/3 and 3/3 in held-out tests) and says so.

## E. Engineering

**25. What was the HTTP 500?**
A lazy-import race in `transformers` between parallel first requests, then GPU out-of-memory with no recovery, after which every request returned 503. Fixed with a start-up preload, an inference lock, a memory-budgeted model cache with least-recently-used eviction and one retry on out-of-memory. 66 concurrent requests over 10 models now all return 200.

**26. What bugs did the second pass find that the tests had missed?**
(a) MobileNetV2 v3 and CNN v3 were served on a single view while their thresholds were fitted on flip-averaged logits (confidence off by up to 0.26) — found by comparing served and offline predictions on real photographs; (b) EXIF orientation was never applied, so phone photographs were analysed sideways; (c) a real-browser test showed that cited knowledge-base passages were not displayed for confirmed v3 results; (d) a purely lexical "unanswerable question" check refused 26 % of legitimate questions — measured on development data and rejected before the final test.

**27. How is the front end tested?**
Vitest (85 tests), a real-browser suite over the DevTools protocol against the running Flask backend and real checkpoints (headless Edge; 31/31 for the v3 flow, 59/59 for the original app), and a concurrency stress test. No physical phone was available; the camera path was tested with an emulated device.

**28. What would you do with an independent dataset?**
Build a new sealed set first, then retrain on cleaned data, re-fit the thresholds and gates, and evaluate each class once; add classes for the unsupported conditions that cause the remaining false confirmations.

## F. Limitations (say them first)

* Real-world classification accuracy is **below 90 %** and unproven beyond development data; 33 of 36 classes have no independent field evaluation.
* Most photographs end UNCERTAIN (13.6 % CONFIRMED); false confirmation is reduced but **not zero**.
* The knowledge base is unreviewed by an expert; five of its claims disagree with a source.
* No real phone / webcam test; the server is a development server without authentication.
* Single training seeds; the custom CNN is weak (33 %).


## G. Final run (2026-11-16, evening) — expected extra questions

**Why only two models in the demonstration?** The Custom CNN is the weakest real-world model (33 % on the development set) and adds nothing to the decision: the CONFIRMED rule uses the primary model only.
It is preserved, evaluated and reachable (`/api/models?all=1`, the "Show preserved models" toggle), just not part of the main workflow.

**Did you improve real-world accuracy?** No — and that is a result. Eight controlled experiments from the same checkpoint with a control run: MobileNetV2 factors were all ≤ control (71.1 %); the two ViT runs differ
from the baseline by less than the ±1.9-point noise and disagree in sign between the two development sets. Best development accuracy 76.4 % (ViT, served) / 78.3 % (control, not adopted). The target needs new
expert-labelled photographs and a new sealed set; the structure and validator for that collection are in `ml/realworld/expert_collection/`.

**Why not average the two models' probabilities?** Averaging needs calibration and validation on data that did not influence it; the earlier soft vote belongs to the v2 profile and was not validated for v3. The two
models are shown side by side and their agreement is displayed; the verdict comes from the primary model's calibrated confidence plus the two veto-only gates.

**What did the RAG verification find?** Both models drive the same retrieval correctly (216/216 grounded, scoped, verbatim-cited), but it exposed a real defect: inflected words ("prevented", "treated") caused false
refusals; fixed with a regression test. The assistant still answers some missing-information questions (8/12 refused).

**Is the knowledge base correct?** Not established: 5 claims differ from at least one source (two are real disagreements between authorities); no agronomist reviewed it; it was deliberately left unchanged.

**How do I start it?** Double-click `start_plantify.bat`; it waits for the backend, starts the frontend, checks that a request from port 5173 reaches the API, opens the browser. `stop_plantify.bat` stops it.


## H. V6 (2026-11-16, night)
**Did V6 reach 90 %?** No. Development accuracy rose from 76.4 % to 78.2 % by a calibrated log-linear fusion of the two models (weights fitted on one development set, evaluated on another with a paired
bootstrap); no training variant helped. **Why fusion now and not before?** It was only adopted after a pre-declared rule (>= 1.5 points, CI above 0, stable under re-fitting) and with the threshold re-fitted so
accuracy and coverage improved together and false confirmations did not rise. **Does image quality explain the errors?** Mostly no: only grain / over-sharpening validated; glare, darkness and clutter did not reduce
accuracy, so they never block a photo. **What does the assistant still get wrong?** Paraphrased ordinary questions (about 60 % correct on fresh sets); it refuses prices, prevalence, forecasts, legal questions and
invents no citations. **Are the knowledge-base disagreements fixed?** No: they are recorded as proposed corrections, unapplied and unreviewed by an agronomist.
