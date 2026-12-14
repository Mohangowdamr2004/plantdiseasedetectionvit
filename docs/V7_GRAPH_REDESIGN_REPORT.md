# V7 Premium — Model-graph redesign (confusion matrix)

Scope: **only how the matrices are displayed** on the Models page. The evaluation data, `ml/reports/eval/*/metrics.json`, the confusion-matrix PNGs, `model_comparison.json`, the models, thresholds and metrics are unchanged (SHA-256 check in `docs/V7_FINAL_INTEGRATION_REPORT.md`).

## 1. The problem and the fix

Before: three 36 × 36 matrix **images** side by side (PNG files), each too small to read, with no tooltips, no zoom, and long class names unreadable.

After (`frontend-react/src/components/ConfusionExplorer.jsx`, used by `pages/Compare.jsx`):

| Requirement | Implementation |
|---|---|
| Model selector (ViT-B/16, MobileNetV2, Custom CNN) | segmented control; **one** matrix at a time. The Custom CNN is labelled "Custom CNN (archived)" because it is not part of the two-model workflow; it stays selectable here and the archived toggle still governs the tables/bar charts, as before |
| Large, clear, readable | an SVG heat map sized to the container (cell 13–24 px, 30 px in full screen), crop blocks marked by dashed separators, numbers printed in off-diagonal cells when the cell is large enough |
| Axis labels | "Actual disease →" (rows) and "Predicted disease →" (columns) |
| Refined heat-map design | rounded cells with a hairline gap, row/column band and cursor highlight, two single-hue ramps (below) |
| Legend | three entries: correct (green ramp, 0 → 100 %), mistake (amber ramp, one image → ≥ 5 %), empty (no image) |
| Hover tooltips | actual class, predicted class, count, and the share of that disease's test images ("Mistake: 7 images (2.8 % of the 247 … test images)" / "Correct: 242 of 245 (98.8 %)"); also by keyboard (arrow keys) |
| Long names readable | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` → "Corn (maize) · Cercospora leaf spot Gray leaf spot" (clipped on the axes, **full text in the tooltip and in the mix-up list**) |
| Zoom / full screen | zoom −/+ (10–40 px per cell), *Fit*, *Full screen* (modal, `Escape` closes) |
| Responsive | the chart scrolls inside its own frame (no page scroll) and fits the container by default; verified at 390, 768 and 1440 px |
| Simple explanation | four plain-language bullets under the chart: diagonal = correct, off-diagonal = mistakes, darker = higher proportion, lighter = lower, and that the figure is laboratory-only |
| Three mix-ups first | "The three biggest mix-ups" cards (count, actual → predicted, share of that class); the rest in a `<details>` "Show all remaining mistakes (N)" scrollable list |
| Data not altered | new **read-only** endpoint `GET /api/model/confusion-matrix-data/<eval>` returns the matrix exactly as stored plus a *listing* of its off-diagonal cells; a test asserts equality with `metrics.json` for all three models |

**Colour logic** (follows the project's sequential-colour rules: one hue per meaning, light → dark = low → high, dark mode has its own steps rather than an inversion): shares are *row-normalised* (the share of that disease's test images). Correct cells use a green ramp; mistakes use a separate amber ramp starting at 38 % strength so that a single mis-classified image is visible even though it is a tiny share of a class (the ramp reaches full strength at 5 %). A legend states both ramps; the tooltip and the mix-up list give the exact counts, so colour is never the only carrier of information. Accessibility: the SVG has `role="img"` with a summary label, is keyboard-focusable, and the mistake list is a text alternative to the chart.

## 2. Three evidence categories kept apart

The Models page now has three labelled sections with their own headings, numbered markers and a jump bar, and nothing is combined across them:

1. **Current system on real-world photographs** — development set, labelled "development set — not independent" (existing panel, unchanged).
2. **Laboratory test split** — the existing banner stating that these results are single leaves on plain backgrounds and "do not measure accuracy on field photographs"; metric bars, **the confusion-matrix explorer**, details table, size/latency, reference models. The matrix summary carries a "laboratory test split" badge.
3. **Earlier external baseline** — the existing "Independent real-world photographs — earlier baseline" panel (unchanged), including its statement that it is not the system now in use.

Laboratory accuracy is never presented as real-world accuracy (the Vitest suite's existing assertions on those sentences still pass).

## 3. What the matrices say (from the stored data, laboratory split, 9 645 test images)

| Model | Correct | Mistakes | Distinct mix-ups | Largest mix-ups (count) |
|---|---|---|---|---|
| ViT-B/16 | 9 624 | 21 | 12 | Corn Cercospora leaf spot → Corn Northern leaf blight (7); Cherry healthy → Potato healthy (3); Tomato yellow leaf curl virus → Tomato bacterial spot (2) |
| MobileNetV2 | 9 619 | 26 | 15 | Tomato yellow leaf curl virus → bacterial spot (3); Tomato target spot → spider mites (3); Corn Cercospora → Northern leaf blight (3) |
| Custom CNN (archived) | 9 608 | 37 | 19 | Corn Cercospora → Northern leaf blight (7); Corn Northern leaf blight → Cercospora (4); Apple healthy → Peach healthy (4) |

(Ties are ordered by class name, so "the three biggest" is deterministic.) The accuracy differences between models are a handful of images and are not evidence about field photographs.

## 4. Evidence

* Vitest (`src/test/premium.test.jsx`): one matrix at a time, the three selector labels, explanation text, three mix-ups plus an expandable remainder, switching models fetches the other matrix, keyboard tooltip with both class names and the count, full screen opens/closes with `Escape`, an unreadable matrix shows "Matrix unavailable" instead of a drawing; the existing Compare tests pass unchanged.
* pytest `test_confusion_matrix_data_endpoint_is_read_only_and_matches_the_stored_evaluation`.
* Real browser (`frontend-react/qa/premium_qa.mjs`, screenshots in `docs/v7_premium_ui/shots/compare_*`): exactly one `.cm__svg`, three tabs, axis titles and legend present, **hovering the Corn Cercospora → Northern leaf blight cell shows both names and "Mistake: 7"**, a diagonal cell reads "Correct: n of N", three mix-ups then an expandable list, switching to MobileNetV2 and the Custom CNN, full screen and `Escape`, dark theme.

## 5. Limitations

* Row labels are clipped to 36 characters on the axes (full names are in the tooltip/list); at the smallest zoom the labels are 9 px — zoom or full screen for comfortable reading.
* The matrices are laboratory-split matrices only; no confusion matrix exists for the real-world development set in the stored data, so none is shown.
* Printing/exporting the chart as an image is not implemented (the original PNGs remain available through `/api/model/confusion-matrix/<eval>`).
