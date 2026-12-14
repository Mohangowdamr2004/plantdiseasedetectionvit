# Manual hardware test checklist — status: **PENDING (no webcam / phone was available to the automated run)**

The automated suites exercised the camera path only with an **emulated** device (Chromium fake camera + Vitest). Nothing below has been performed on real hardware.
Tick each line yourself and write the result next to it; do not report a line as passed until it was done.

Start: double-click `start_plantify.bat` (wait for "Plantify is running"), open `http://localhost:5173`.

## A. Laptop webcam (Chrome or Edge)
| # | Step | Expected | Result |
|---|---|---|---|
| A1 | Detect → Camera → click "Allow" | live preview appears, no console error | ☐ |
| A2 | Capture a printed/real leaf | still frame shown; Retake and Use buttons | ☐ |
| A3 | Use the capture → analyse (ViT-B/16) | a result page with a state (CONFIRMED / UNCERTAIN / REJECTED) | ☐ |
| A4 | Same capture with MobileNetV2 | result page; model name MobileNetV2 | ☐ |
| A5 | Block camera permission, reopen | clear message, upload alternative offered | ☐ |
| A6 | Leave the page / press Retake | camera indicator light turns off | ☐ |
| A7 | Point the camera at a face / desk (non-plant) | REJECTED, **no disease label** | ☐ |

## B. Phone (same Wi-Fi) — only if the dev server is reachable from the phone
Vite binds to localhost by default; to test from a phone run `npm run dev -- --host` in `frontend-react` **on a trusted network only**, and note that browsers allow the camera
only on `https://` or `localhost` — for a phone use the **upload from camera roll** path or an HTTPS tunnel. Record which path was used.
| # | Step | Expected | Result |
|---|---|---|---|
| B1 | Take a leaf photo in portrait, upload it | correct orientation (EXIF handled), result page | ☐ |
| B2 | Same photo rotated 90° | same candidate class | ☐ |
| B3 | A blurred photo | LOW_QUALITY_IMAGE, no diagnosis | ☐ |
| B4 | Layout at phone width | no horizontal scrolling, buttons reachable | ☐ |

## C. Record
Device / browser / OS, date, tester, and any failure with a screenshot. Add the table to `docs/TESTING_REPORT.md` when done.
