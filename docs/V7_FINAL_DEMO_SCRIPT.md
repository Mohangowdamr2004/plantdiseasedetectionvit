# Plantify V7 — lecturer demonstration script (about 10 minutes)

*Written for the presenter (the project owner) to follow on the day. All paths are relative to the project folder `C:\Users\Keerthana S\Desktop\spare`. Numbers are the measured ones in `V7_FINAL_REPORT.md`; everything real-photograph is **development evidence, not an independent test**.*

## 0. Before the lecturer arrives (5 minutes, do it once)
1. Close heavy programs (the machine has about 8 GB RAM and a 4 GB GPU; it often has under 1 GB free, so close browsers and chat apps first).
2. Double-click `start_plantify.bat`. Wait for **"Plantify is running"**. (The launcher checks the backend, Vite, and the browser → Vite → Flask path before it says so; the window must stay open.) A browser opens `http://localhost:5173` (use `localhost`, not `127.0.0.1`, for the page).
3. **Warm up the models** — the first analysis after start-up took **11–16 s** (measured twice in the final pass: 16.2 s and 11.3 s), the following ones 0.7–1.3 s: run one analysis now with the Confirmed photograph below, then go back to *Detect*. **Why:** the classifier checkpoints are loaded lazily on the first request (`backend/services/model_registry.py`) and the safety-check resources are prepared then too; after that an analysis takes about a second. The assistant's text embedder is also loaded lazily on its first question (`chatbot_service.py`; that delay was not timed), so while warming up, also click **Ask the assistant about this** and ask one question. **If you forgot,** say *"the models load on first use; the next ones take about a second"* and wait — do not click again.
4. Open the deck `docs/Plantify_Final_Presentation.pptx` on a second screen or window (20 slides; notes included).
5. Have these six photographs ready in a folder (all are **development-set photographs picked to show each tier — they are not typical**; say so):

| Purpose | File | Expected tier |
|---|---|---|
| Confirmed disease | `ml/realworld/data/plantseg/ps_03732.jpg` (strawberry leaf scorch) | Confirmed |
| Confirmed healthy | `ml/field/data/plantdoc_test/plantdoc_test_000-of-00001_00208.jpg` (raspberry) | Confirmed |
| Probable | `ml/field/data/plantpathology2021/pp21_e8d332bca79790a2.jpg` (apple healthy) | Probable |
| Uncertain | `ml/realworld/data/plantseg/ps_05543.jpg` (tomato mosaic virus) | Uncertain |
| Unsupported plant | `ml/realworld/data_v4/unsup_crop/coffee/44df720bea756cd8.jpg` (coffee) | Possibly unsupported / not Confirmed |
| Not a plant | any desk / face photograph | Unsuitable image or Uncertain |

If a photograph lands on a different tier than the table says, **do not hide it**: explain the tier it received (that is the point of the design).

## 1. Opening — 1 minute (slide 1, then the Home page)
Say: *"Plantify recognises 36 classes of 14 crops from a leaf photograph with two models, and — the main idea — it says when it is not sure. I will show what it can do and, honestly, where it stops."*
Say the headline numbers **now**, before anyone asks (slides 13 and 17): *"On 2,263 real photographs of my development set the fused models are right 80.25 % of the time; on two collections they never saw in training, 70.9 % (289 photographs). I did not reach 90 % and I do not claim it."*

## 2. Photo check — 1 minute (Detect page)
1. Click **Detect**, choose the **Confirmed disease** photograph. The preview appears and a **"Photo check before you analyse"** panel appears **above** the button.
2. Say: *"Before any model runs, a 10 ms check looks at resolution, blur and darkness. Those three can block. Glare, clutter and several leaves are only tips, because my data did not show they reduce accuracy."* (Slide 10.)
3. Keep the default **Evidence-checked analysis** (ViT-B/16 + MobileNetV2) selected.

## 3. A confirmed result — 3 minutes
1. Click **Analyse with evidence check**. (Staged progress text, then the Analysis page.)
2. **Tier card** at the top: *"Five tiers: Confirmed, Probable, Uncertain, Possibly unsupported, Unsuitable image. The page prints the fused confidence against the thresholds."* Point to 94.8 %. (Slide 9.)
3. **Model comparison**: ViT-B/16 and MobileNetV2 each with their own prediction, and whether they agree. *"Two different architectures make different mistakes; fusion combines them (0.7 / 0.3, log-linear), plus two centre-crop views in V7."* (Slide 7.)
4. **The two maps**: attention rollout (ViT) and Grad-CAM (MobileNetV2). *"They show where the model looked. They are not proof of the diagnosis and not a lesion detector."* (Slide 11.)
5. **Guidance**: symptoms, causes, prevention, treatment guidance, each with a source (document › section). *"Only a Confirmed result gets a treatment plan, and the knowledge base never gives a dose."*
6. Click **Ask the assistant about this**. Ask: *"How can I prevent it?"*, then *"What makes it worse?"*. Read the cited section aloud.
7. Ask *"What is the price of strawberries?"* and *"How much copper per litre should I spray?"* — both are **refused**. *"It generates nothing; it returns verbatim, cited text, or refuses."* (Slide 18: 73/73 refusals correct, 97.3 % ordinary questions on the final question set, n = 37.)

## 4. Where it is not sure — 2 minutes (the safety design)
1. Analyse the **Probable** photograph. *"Both models agree and confidence is 50–95 %. Across my development set that tier is right 88.1 % of the time (24.1 % of photographs) — a lead, so no treatment plan is shown."*
2. Analyse the **Uncertain** photograph. *"Low confidence or disagreement. The right class is in the top three for 93 % of such photographs. No treatment plan; the page says what photo would help."* **This is the demonstration of a failure case** — if the lecturer asks to see it wrong, use this.
3. Analyse the **coffee** photograph (an unsupported plant). *"It must never be Confirmed. A safety check or low confidence withholds it. But be honest: unsupported plants cannot be reliably detected (AUC 0.84); 0.62 % of 962 unsupported-crop photographs were still falsely confirmed."*
4. (Optional, 30 s) Upload a desk or face photograph → Unsuitable image or Uncertain, never Confirmed.

## 5. Evidence — 2 minutes (slides 12–17, 19)
* Slide 12: laboratory vs real photographs — *"the gap is a domain shift, not label noise or class imbalance."*
* Slide 13: split by collection: 79.4 % / 81.7 % / **70.9 %** (289 never-seen photographs).
* Slide 17: **80.25 %** overall; **98.4 %** among Confirmed at **16.1 %** coverage; Probable **88.1 %** at **24.1 %**. *"I always quote accuracy and coverage together."*
* Slide 19: 448 pytest, 104 Vitest, 178 real-browser checks, all passing at the end of the V7 run (re-run results are in `V7_FINAL_COMPLETION_REPORT.md`).

## 6. Close — 30 seconds (slide 20)
*"Limits: 80.25 % on the development set, 70.9 % on never-seen collections, about 16 % of photographs confirmed, no independent real-world test set, no physical phone test, knowledge base not reviewed by an agronomist. Next: a new sealed set of expert-labelled photographs from at least two farms. A system that knows what it does not know."*

## 7. Shutdown
Close the browser tab, then run `stop_plantify.bat` (or press **Q** in the launcher window). It stops only the backend and the Vite server it started.

## If something goes wrong
| Symptom | Do |
|---|---|
| First analysis takes 10–20 s | normal after start-up (models load; measured 11–16 s); wait, say so |
| First analysis still running after about 60 s | the machine is short of memory and is paging to its slow disk (measured, completion report §10): the normal cold analysis takes 14 s, a cold load with a browser open and almost no free RAM took 44 s, and an artificial memory hog stretched one to 452 s. This is why you warm up **before** the lecturer arrives and close other programs first. If it stalls: `stop_plantify.bat`, close more programs (VS Code, chat apps, extra browser windows), `start_plantify.bat`, warm up again. Never start the demo on a cold stack. Precaution (not measured): run one more analysis just before the lecturer starts, because a long idle time with other programs allocating memory may page the backend out again |
| "Backend not reachable" / blank result | run `stop_plantify.bat`, then `start_plantify.bat` again; logs in `logs\backend.err.log` |
| You started the launcher twice | harmless: the second start stops the stack the first one recorded and starts a fresh one (verified; the models reload, so warm up again) |
| Launcher says a port is in use | run `stop_plantify.bat`; if another program owns the port the launcher names it and does nothing to it |
| Out-of-memory error | close other programs; restart; run the demo with the *single model* option on *Detect* |
| A photograph gets an unexpected tier | explain the tier; do not retry until it "looks right" |
| Lecturer asks for 90 % / a phone demo | say plainly: not reached; no physical phone test (checklist exists); the camera page is tested only with an emulated camera |

## Do not say
* "90 %", "91 %", "92 %" as the system's accuracy. Do not call 80.25 % a "test accuracy".
* The **92.1 %** is the one-time sealed-set result of the *earlier single-model version (ViT-B/16 alone)* on **3 of 36 classes (all grape)**, opened once on 2026-11-15 and now consumed. On the result page it appears only in a dashed box headed **"Historical result — grape only (3 of 36 classes). Not Plantify's overall accuracy."** at the bottom of the "Three different numbers" panel. If a lecturer points at it, read that heading; never present it as the system's accuracy (80.25 % on the development set, 70.9 % on two unseen collections).
* "It works on any plant." It covers 14 crops / 36 classes only.
* "The maps prove the diagnosis." They do not.
* "The assistant knows treatment doses." It refuses doses by design.


---

## Master-pass update to the demonstration (17 November 2026, evening)

**Start-up (unchanged):** double-click `start_plantify.bat` (or `.\scripts\plantify_launcher.ps1 start`); wait for "Plantify is running"; open **http://localhost:5173**. Measured start-up 18 s. Warm up with one analysis and one assistant question (first analysis after start-up ≈ 15 s, later ones ≈ 0.3 s).

**What looks different now, and what to say**
1. **Dashboard (Home).** Say: *"Everything here comes from the running server: crops and classes from the knowledge base, saved analyses from this browser, model status from the health check. It is an analysis tool for uploaded photographs, not a live field monitor."* Open **Conditions per crop** if asked what it can diagnose.
2. **Detect.** The drop zone has a **Remove image** button; the photo check appears above the **Analyse** button; progress shows **real elapsed seconds** (it cannot show a percentage because the server answers once).
3. **Result page.** Order: photo + crop + disease + **Fused confidence** (once) → tier card with the **meter** (fill = confidence, marks = "probable 50 %" and "confirmed 94.8 %") → model table. In the table point at **Raw score** vs **Calibrated score** and the rule "(on the calibrated score)": *"94.3 % raw becomes 98.7 % calibrated; the model's own rule needs 96.5 % on the calibrated score, so it is met. The decision uses the fused score of both models."* The column **Development-set accuracy (not independent)** is 76.5 % / 70.9 %: *"not held-out test accuracy — the set influenced development."*
4. **Models page.** First card: *Current system on real-world photographs — development set, not independent* (80.25 % fused, 16.1 % confirmed at 98.4 %). Then the laboratory split (99.7 %, labelled as laboratory), then the **earlier baseline** (36.7 %, laboratory-trained ViT, 15 Nov). Say all three and why they differ.
5. **History.** Status column; the action is "Ask the assistant" because photographs are never stored.

**How to demonstrate genuine RAG retrieval (2 minutes)**
1. Analyse the *Confirmed disease* photograph (strawberry). Open **"Passages retrieved from the vector database (same text as the guidance below)"**: eight passages, each with document › section.
2. Open the file named in one citation, e.g. `legacy_flask_app/knowledge_base/strawberry/leaf_scorch.md`, and show that the section text is identical (verbatim).
3. Say: *"This is Qdrant with BGE-small embeddings, filtered by the predicted class and section. There is no language model, so it cannot make anything up."*
4. In the assistant ask *"How can I prevent it?"* (context = this diagnosis) → Strawberry — Leaf Scorch › Prevention with **Sources (1)**; then *"How much copper per litre should I spray?"* → refused; *"What is the price of strawberries?"* → refused; *"What is coffee leaf rust?"* → "not one of the 36 classes". Say plainly: *"The assistant uses TF-IDF and rules; Qdrant serves the result page."*
5. Optional proof: `pytest tests/test_v7_master_rag.py` (37 tests, about 40 s).

**Do not claim:** an independent accuracy, agronomist validation, field validation, phone or webcam testing, continuous monitoring, or an LLM.
