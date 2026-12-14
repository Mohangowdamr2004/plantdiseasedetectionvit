# Plantify V7 — manual execution guide (about 45 minutes, one person)

*Written for the project owner, who will run the checks that no automated run could do. **Nothing in this guide has been performed.** Every result cell is empty until you fill it in, and the results go into the table at the end. The full step list with expected results is `V7_MANUAL_TEST_CHECKLIST.md`; this guide is the short route through it. All paths are relative to `C:\Users\Keerthana S\Desktop\spare`.*

## 0. Before you start (once)
1. Close the editor, extra browser windows and chat apps. Open Task Manager → Performance → Memory and write down **Available** (the machine has 8 GB; with ≈ 0.2 GB available a cold model load took 44 s, with 0.7–1.0 GB about 14 s).
2. Double-click `start_plantify.bat`, wait for **"Plantify is running"**, open `http://localhost:5173`. Run one analysis and one assistant question (warm-up).
3. Keep the **Detect** page on its default, *Evidence-checked analysis*.
4. Mark each result **PASS**, **FAIL** (write what you saw, take a screenshot) or **NOT DONE**.

## 1. Webcam and camera permissions (laptop, 10 min) — checklist C1–C4
| Step | Do | PASS when |
|---|---|---|
| 1 | Detect → tab **Use the camera** → **Start camera** → in the browser prompt choose **Allow** | live preview of the webcam appears |
| 2 | Hold one leaf in front of the camera → **Capture photo** → **Analyse with evidence check** | the captured photo and the *Photo check* panel appear, then a result page with a tier |
| 3 | **Webcam light**: watch it at three moments — right after *Capture photo*; after *Start camera* → **Stop camera**; after *Start camera* then clicking *Home* while the preview is live | light is **off** each time (and on again after **Retake photo**) |
| 4 | Click the lock icon in the address bar → Camera → **Block**; reload; **Start camera** | the message "Camera permission was denied …" and the buttons **Try again**, **Upload a photo instead**, **Use the phone camera app** |
| 5 | Reset the permission to *Ask/Allow* afterwards | — |
Record: browser and version, laptop model, whether the light behaved as expected.

## 2. Phone upload (10 min) — checklist C5, C5b
1. **Stop the launcher stack** (`stop_plantify.bat`). Open two PowerShell windows in the project folder:
   * window 1: `.\.venv-plantify\Scripts\python.exe -m backend.app`
   * window 2: `cd frontend-react` then `npm run dev -- --host`
2. Phone and laptop on the **same private Wi-Fi**. If Windows asks about Node.js through the firewall, allow **private networks only**. Find the laptop address with `ipconfig` (IPv4). On the phone open `http://<that address>:5173`.
3. **Upload a photo**: pick a portrait photograph from the camera roll → *Analyse with evidence check* → **PASS** when the leaf is upright in the preview and a result page with a tier appears.
4. **Use the camera** → **Use the phone camera app** → take a photo → **PASS** when the photo comes back and can be analysed. (The *live preview* will not start over plain `http://<address>`: browsers allow it only on `https` or `localhost`; the page says so. That message is the expected result, not a failure.)
5. Record the path used (LAN upload, camera app) and the phone model and browser. Stop both windows afterwards and restart with `start_plantify.bat`.

## 3. Mobile layout (5 min, on the phone) — checklist C6
On the phone, open **Home, Detect, a result page, Assistant, History, About**. **PASS** per page when: no sideways scrolling of the page; the five tier steps wrap; tables scroll *inside* their card; buttons are tappable; the *Photo check* panel is readable. (Desktop DevTools "device mode" is only emulation and was already tested; it does not count here.)

## 4. Dark, blurred, distant and non-plant photographs (10 min) — checklist B1–B7
Take each photograph with the phone, copy it to the laptop (or upload from the phone as in §2), choose it on **Detect** and read the *Photo check* panel **before** pressing Analyse; then press Analyse and record the tier. Once a photograph is chosen the Analyse button is not disabled; "blocking" advice means *the photograph is likely to be declined*.
| Photograph | How to make it | Expected before analysing | Expected tier if you analyse anyway |
|---|---|---|---|
| Dark | one leaf in a dim room, preview visibly dark (limit: mean brightness below 81 of 255) | *Problem*: too dark | Unsuitable image or Uncertain (a *Confirmed* result here would be a finding) |
| Blurred | move the phone while shooting (limit: sharpness below 33.6) | *Problem*: out of focus | same |
| Distant | stand back so that the leaf fills about a third of the frame | a *tip* to move closer, not a block | most often Uncertain (the largest accuracy loss in the degradation test) |
| Non-plant | desk, face, keyboard | *Problem* or no advice | Unsuitable image, Possibly unsupported or Uncertain — a *Confirmed* disease here would be a serious finding |
If the panel does **not** flag a photograph that you expected it to flag, that is a finding: record the photograph and what the panel said. Do not retry until it "looks right".

## 5. PowerPoint presentation mode (5 min) — checklist item A5
1. Open `docs/Plantify_Final_Presentation.pptx` in PowerPoint (20 slides, notes on every slide).
2. Connect the projector or second screen: **Win + P** → *Extend*.
3. **Slide Show** tab → tick **Use Presenter View** → **From Beginning** (F5). The notes must appear on your screen, the slides on the projector.
4. Step through all 20 slides with the arrow keys. **PASS** when: no slide is cut off or distorted on the projector; the four charts (slides 7, 12, 14, 18) are visible and legible from the back of the room; the text is readable; the notes are readable; Esc returns cleanly.
5. Record: projector resolution, any slide that looked wrong (slide number).

## 6. Results (fill in; leave blank what you did not do)
| Check | Date | Device / browser | Result | Notes |
|---|---|---|---|---|
| §1 webcam: preview, capture, analyse | | | | |
| §1 webcam light off (3 moments) | | | | |
| §1 permission blocked → message and upload fallback | | | | |
| §2 phone upload | | | | |
| §2 phone camera app | | | | |
| §3 mobile layout (six pages) | | | | |
| §4 dark | | | | |
| §4 blurred | | | | |
| §4 distant | | | | |
| §4 non-plant | | | | |
| §5 presentation mode, notes, projector | | | | |
Add the filled table to `docs/V7_FINAL_COMPLETION_REPORT.md` (a new section) and to `docs/V7_TESTING_REPORT.md`. A check that fails is **not** a reason to hide the demonstration feature; it is a limitation to say out loud (`V7_KNOWN_LIMITATIONS.md` item C13).
