# V7 UI / UX redesign report

*Master pass, 2026-11-17. The redesign changes presentation and information layout only: no endpoint was removed or changed, and every DOM hook used by the test suites (`input[type=file]`, `input[name=model|mode|show-preserved]`, `.msg`, `.msg--bot`, `img[alt="Selected leaf preview"]`, `button[aria-expanded]`, `data-testid`s) is preserved.*

## 1. Design system (`frontend-react/src/styles/app.css`, rewritten)

| Token | Value | Use |
|---|---|---|
| Forest (primary) | `#1f4d3a` | headings, primary buttons, sidebar, active states |
| Leaf (secondary) | `#3f9a5f` / tint `#e3f1e7` | meters, accents, soft surfaces |
| Background | `#f7f5ef` warm off-white | page |
| Card | `#ffffff`, 1 px `#e3e0d4` border, soft shadow | all surfaces |
| Ink / muted | `#1f2a26` / `#5b6862` | text |
| Status | warn `#9a5b06`, error `#a8261b`, info `#17608f` (each with a tinted background) | banners, badges |
| Radius | 10 / 14 / 20 px | small / card / hero |
| Type | system UI stack (Inter if installed), no web font | nothing to download: the demo works offline |
| Motion | 150 ms colour/shadow transitions only; `prefers-reduced-motion` honoured | restrained |
| Icons | inline SVG set (7 nav icons, upload icon) | no icon dependency |

Only one gradient is used (the welcome card). No new npm dependency was added.

## 2. Pages and components changed

| Page / component | Change |
|---|---|
| Shell: `App.jsx`, `Navbar.jsx`, `Footer.jsx` | persistent forest-green **sidebar ≥ 1024 px**, top bar with a 44 px menu toggle below; icons; 404 page with a way back |
| **Dashboard** `Home.jsx` | welcome card with the two real actions; KPIs (crops, classes, saved analyses — each with its definition); recent activity (this browser's saved analyses); system status (backend, both models, knowledge base, vector database); crop coverage with healthy reference photographs and "Conditions per crop". Sources: `/api/models`, `/api/health`, `/api/history`, `/api/coverage`, `/api/reference/healthy`. A failed source hides only its own panel |
| **Detect** `Detect.jsx` | drag-over state, drop zone icon, file name and size, **Remove image**, formats and size limit, photo-check panel above the button, analysis mode as two options (Evidence-checked first), `Analyse` ignored while busy, progress = real elapsed seconds |
| **Result** `Analysis.jsx`, `AnalysisPanels.jsx`, `ResultPanels.jsx` | header card with photo + crop + disease + fused confidence; tier card with a **confidence meter** against its thresholds; model table (raw / calibrated score, own rule, development-set accuracy); checkpoint hashes, per-class scores, map caveats, retrieved passages and source list behind disclosures |
| **Models** `Compare.jsx` | "Current system on real-world photographs (development set — not independent)" first, then the laboratory split (labelled), then the earlier baseline (labelled) |
| **Assistant** `Assistant.jsx` | chat shell, avatars, timestamps, typing indicator, suggested questions from the API, sources and follow-ups, **retry that never duplicates a question**, clear conversation |
| **History** `History.jsx` | Crop, Predicted condition, Date, Status, Confidence, Model, Action; stacked cards below 700 px |
| **About** `About.jsx` | what it does, how a photograph is processed, limitations |
| `QualityPanel.jsx` | the staged "progress" replaced by elapsed seconds (no fake ticks) |
| New backend, read-only | `GET /api/coverage`, `GET /api/model/current-evaluation` |

**"View result" in History was not built**, deliberately: photographs and full results are never stored, so a button with that name could not work. The row offers "Ask the assistant" (works from the saved label).
**Camera**: the existing camera capture is kept and restyled; it was tested only for rendering (no webcam on this machine).

## 3. Before / after screenshots

Real captures of the real application (backend and models running, one real analysis), headless Edge. Before = the pre-redesign frontend built from `backups/pre_v7_master/`.

| Page | Before | After |
|---|---|---|
| Dashboard 1440 | [before](v7_master_ui/before/dashboard_1440.jpg) | [after](v7_master_ui/after/dashboard_1440.jpg) |
| Detect with a photo 1440 | [before](v7_master_ui/before/detect_with_image_1440.jpg) | [after](v7_master_ui/after/detect_with_image_1440.jpg) |
| Confirmed result 1440 | [before](v7_master_ui/before/result_confirmed_1440.jpg) | [after](v7_master_ui/after/result_confirmed_1440.jpg) |
| Models 1440 | [before](v7_master_ui/before/models_1440.jpg) | [after](v7_master_ui/after/models_1440.jpg) |
| Assistant 1440 | [before](v7_master_ui/before/assistant_1440.jpg) | [after](v7_master_ui/after/assistant_1440.jpg) |
| History 1440 | [before](v7_master_ui/before/history_1440.jpg) | [after](v7_master_ui/after/history_1440.jpg) |
| About 1440 | [before](v7_master_ui/before/about_1440.jpg) | [after](v7_master_ui/after/about_1440.jpg) |
| Dashboard 375 | [before](v7_master_ui/before/dashboard_375.jpg) | [after](v7_master_ui/after/dashboard_375.jpg) |
| Assistant 375 | [before](v7_master_ui/before/assistant_375.jpg) | [after](v7_master_ui/after/assistant_375.jpg) |
| Result 375 | — (before-capture at 375 had no analysis) | [after](v7_master_ui/after/result_confirmed_375.jpg) |

All 6 widths × 10 pages are in `docs/v7_master_ui/after/` (56 images); before-captures exist for 375, 768 and 1440 (26 images).

## 4. Responsive verification (automated, real browser)

`frontend-react/qa/master_screens.mjs`; data `docs/v7_master_ui/after/report_<width>.json`; log `ml/reports/v7/master/logs/sweep.log`. Widths **375, 390, 768, 1024, 1440, 1920**; pages: dashboard, detect, capture, detect-with-photo, confirmed result (a real analysis at 375, 768, 1440), models, assistant (a real question), history, about, 404 → **54 page audits**.

| Check | Result |
|---|---|
| Horizontal page overflow | **0 of 54** |
| Elements wider than the viewport (outside scrolling tables / chat) | 0 |
| Broken images | 0 |
| Images without `alt` | 0 |
| Pages with exactly one `<h1>` | 54 of 54 |
| Console errors, uncaught exceptions, HTTP ≥ 400 on `/api/*` | **0** |
| Mobile menu toggle opens all 7 links (375, 390, 768) | yes |
| Drop zone reachable by keyboard (`tabindex=0`, Enter/Space) and `:focus-visible` styles present | yes |
| Touch targets < 40 px on phones | first run found 20 distinct undersized elements (brand link, disclosure summaries, small text links, slider); after the CSS fix only **checkbox inputs 18×18 px (their whole label is clickable)** and the opacity slider (32 px) remain |

## 5. Accessibility checks

* **Contrast** (`ml/reports/v7/master/contrast_check.txt`): 18 colour pairs actually used, WCAG AA normal text ≥ 4.5:1 — all pass (lowest 4.97:1, warn badge; body text 13.6:1).
* Semantics: one `h1` per page, `main` and a labelled `nav`, `role=meter` with an accessible name on both confidence meters, `aria-expanded` on the menu toggle, `aria-live` regions for progress and chat, `role=alert` for errors, labelled form controls.
* Reduced motion honoured. Not tested: a screen reader, high-contrast mode, 200 % browser zoom, a real phone (see limitations).

## 6. Remaining visual issues
* The Confirmed result page is long (guidance is a primary content; technical blocks are folded). A tabbed layout was not adopted because tests and the demo rely on the text being on the page.
* Orange and Squash have no healthy reference photograph, so their dashboard tiles show a plain block.
* The two attention-map cards each repeat the original photo (needed for the side-by-side comparison).
* The recharts charts on the Models page keep their default styling.
* The system font stack means the typeface differs between machines.
