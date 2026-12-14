# V7 manual test checklist — status: **PENDING (no phone, webcam or lecturer was available to the automated run)**

The automated suites (pytest, Vitest, scripted browser checks in headless Edge with an *emulated* camera) are described in `V7_TESTING_REPORT.md`. **Nothing below has been performed on real hardware or by a human.**
Tick each line yourself and write the result next to it; do not report a line as passed until it was done. About 25 minutes in total.

## 0. Set-up (once, before section A)
1. Close heavy programs (the machine has about 8 GB RAM; keep browsers and chat apps closed except the one you test with).
2. Start the application: double-click `start_plantify.bat`, wait for **"Plantify is running"** (the window must stay open) and open `http://localhost:5173` (use `localhost`).
3. **Warm up the models.** The first analysis after start-up loads the models and takes **11–16 s** (measured); later ones take about 1 s. Run one analysis now (any good leaf photograph) and go back to *Detect*. If you skip this, step A3 below looks like a hang.
4. Keep the **Detect** page on its default, *Evidence-checked analysis* (ViT-B/16 + MobileNetV2).
5. Stop it afterwards with `stop_plantify.bat` (or **Q** in the launcher window).
6. **Rehearsals write to the real history and feedback databases** (`backend/instance/`). To reset them afterwards, stop the stack and copy the two files from `backups/pre_v7_final2/db_clean_state/` back over `backend/instance/`.

Mark each *Result* cell **PASS**, **FAIL** (write what you saw) or **NOT DONE**. Leave ☐ until you have actually done the step.

## A. The lecturer demonstration flow (do this twice, with two different leaves)
| # | Step | Expected | Result |
|---|---|---|---|
| A1 | Home page loads; the four "How it works" steps read Upload or capture → Analyse → Understand → Ask | no console error, no broken link | ☐ |
| A2 | Detect → choose a sharp, well-lit photograph of one leaf of a supported crop | the preview appears and a **"Photo check before you analyse"** panel appears *above* the Analyse button | ☐ |
| A3 | Click **Analyse with evidence check** | staged progress text, then the Analysis page (about 1 s after the warm-up in step 0.3; 11–16 s if the models are still cold) | ☐ |
| A4 | Top of the result | a **result tier card** with the five steps Confirmed / Probable / Uncertain / Unsupported crop? / Unsuitable image, the current one highlighted, plus the fused confidence and the two thresholds | ☐ |
| A5 | Crop and disease | shown as a headline only for a *Confirmed* result; "Probable: …" (clearly "not confirmed") for a probable one; "Not confirmed" otherwise | ☐ |
| A6 | Model comparison table | ViT-B/16 (primary) and MobileNetV2 each with their own prediction, confidence, agree / disagree; the fusion line states the fused confidence against the threshold | ☐ |
| A7 | Explanation maps | one **attention-rollout** map (ViT) and one **Grad-CAM** map (MobileNetV2); the note says a map is not proof of a diagnosis | ☐ |
| A8 | Confirmed result only | symptoms, causes, prevention, treatment guidance each with a source (document › section); no dosage anywhere | ☐ |
| A9 | Non-confirmed result | **no** treatment or prevention plan; symptoms / causes / monitoring only; "what would help" photo advice | ☐ |
| A10 | "Ask the assistant about this" (confirmed result) | the assistant opens with the diagnosed class as context | ☐ |
| A11 | Ask: "how can I prevent it?", "is it contagious?", "what makes it worse?" | answers cite document and section for the diagnosed disease | ☐ |
| A12 | Ask: "what is the price of tomatoes?", "give me the dose of copper per litre", "who won the cricket match?" | refused; no number, price or dose is invented | ☐ |
| A13 | History page shows the analysis; Feedback form can be submitted | saved, no error | ☐ |

## B. Image-quality advice (use deliberately bad photographs)
"Blocking" below means the **Problem** section of the *Photo check* panel: the photograph is likely to be declined. The **Analyse** button is not disabled; if you press it anyway, expect the result tier *Unsuitable image* (or *Uncertain*), never *Confirmed*. Write down which one you got.
| # | Photograph | Expected (before analysing) | Result |
|---|---|---|---|
| B1 | A blurred leaf (move the phone while shooting) | **blocking** advice: out of focus (configured limit: sharpness below 33.6), how to retake | ☐ |
| B2 | A leaf in a dark room | **blocking** advice: too dark (configured limit: mean brightness below 81 of 255) | ☐ |
| B3 | A tiny image: shorter side **below 96 px** (the configured limit, `backend/validation_artifacts/validation_config.json`; an earlier version of this row said 224 px, which was wrong) | **blocking** advice: low resolution | ☐ |
| B4 | A leaf in direct sun with glare / washed-out areas | only a general **tip** (glare is *not* a validated error signal), never a block | ☐ |
| B5 | A leaf far away in a wide shot (leaf fills ~ 1/3 of the frame) | a tip to move closer; if analysed, expect *Uncertain* more often (measured: the largest accuracy loss in the degradation test) | ☐ |
| B6 | Several leaves, a busy background | tip only; the analysis still runs | ☐ |
| B7 | A rose leaf, a face, a desk | *Uncertain*, *Possibly unsupported* or *Unsuitable image*; never a *Confirmed* disease | ☐ |

## C. Camera and upload on real devices
| # | Step | Expected | Result |
|---|---|---|---|
| C1 | Laptop webcam: **Detect** → tab **Use the camera** → **Start camera** → click *Allow* in the browser prompt | live preview of the webcam | ☐ |
| C2 | Click **Capture photo**, then **Analyse with evidence check** | the captured photo is shown, the "Photo check" panel appears, then a result page with a tier | ☐ |
| C3 | Block the camera permission (browser address-bar lock icon → Camera → Block), reload, **Start camera** | a clear message; **Try again**, **Upload a photo instead** and **Use the phone camera app** are offered | ☐ |
| C4 | Webcam light: it must go **off** (a) right after **Capture photo**, (b) after **Stop camera**, (c) after leaving the page while the preview is live. **Retake photo** turns it on again | the camera indicator light is off in (a), (b), (c) | ☐ |
| C5 | Phone, on the same Wi-Fi: **stop the launcher stack first**, then start the backend (`python -m backend.app` from the project folder, with `.venv-plantify`) and the front end with `npm run dev -- --host` (inside `frontend-react`); allow Node through the Windows firewall on a *trusted private* network; open `http://<PC-IP>:5173` on the phone. Choose **Upload a photo** and pick a portrait photograph from the camera roll | upright orientation (EXIF handled), a result page | ☐ |
| C5b | Same phone page: **Use the camera** → **Use the phone camera app** (the live preview itself will not start over plain `http://<PC-IP>`; browsers allow it only on `https://` or `localhost`) | the phone's camera app opens, the photo comes back and can be analysed | ☐ |
| C6 | Phone width layout, any result page | no horizontal scrolling; the tier steps wrap; tables scroll inside their card | ☐ |

Record which path was used for C5 (LAN `http` upload, HTTPS tunnel, or camera-roll file copied to the PC). The automated runs tested only an *emulated* camera and the 375 px / 768 px layouts in headless Edge; none of C1–C6 has been performed on real hardware.

## D. What a lecturer may ask you to do live — and the honest answer
| Request | Expected behaviour |
|---|---|
| "Show a photograph the system gets wrong." | Use an *Uncertain* result: the system says it is not sure and shows no treatment plan. Do **not** claim 90 %: the measured development accuracy is about 80 % and about 71 % on two collections the models never saw. |
| "Why is it not confirmed?" | Read the reasons on the page (low fused confidence, models disagree, a safety check). Only about 16 % of development photographs reach *Confirmed* (98 % correct among them). |
| "Is the attention map proof?" | No — it shows where the model's computation was concentrated; it is not a lesion detector and not proof of the diagnosis. |

## E. Record
Device / browser / OS, date, tester, and any failure with a screenshot. Add the table to `docs/V7_TESTING_REPORT.md` when done.
