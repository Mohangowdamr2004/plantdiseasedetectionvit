// Builds docs/Plantify_Final_Presentation.pptx  (node docs/build_presentation.js)
// Every figure is a measured result from docs/ACCURACY_REPORT.md; limits are on the slides, not only in the notes.
const path = require("path");
const pptxgen = require("pptxgenjs");
const SKILL = "C:/Users/Keerthana S/.claude/skills/synced/0aec4ec0-9ff5-49fc-b677-1ca8f859715b_fa179241-9563-4820-a3e6-236f4d38456a/pptx";
const { applyTheme } = require(SKILL + "/scripts/apply_theme.js");

const THEME = {
  name: "Plantify",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: { dk1: "1B2B22", lt1: "FFFFFF", dk2: "1F3D2B", lt2: "EEF3EA", accent1: "3F7D4E", accent2: "97BC62", accent3: "D98E04", accent4: "B3402E", accent5: "2F6F8F", accent6: "6B7A72", hlink: "2F6F8F", folHlink: "6B7A72" },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Plantify - final project presentation";
pres.author = "Plantify project";
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: C.text2 }, objects: [], slideNumber: undefined });
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { text: { text: "", options: { placeholder: "title", x: 0.6, y: 0.35, w: 8.8, h: 0.8, fontFace: "Cambria", fontSize: 30, bold: true, color: C.text2, valign: "middle", margin: 0 } } },
    { text: { text: "Plantify | measured results, limits stated", options: { x: 0.6, y: 5.28, w: 6, h: 0.25, fontSize: 10, color: C.accent6, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6 },
});
pres.defineSlideMaster({
  title: "CLOSE_DARK", background: { color: C.text2 }, objects: [],
});

const card = (s, x, y, w, h, name, fill = C.background2) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.12, objectName: name });
const stat = (s, x, y, w, big, label, color, name) => {
  card(s, x, y, w, 1.6, name + " card");
  s.addText(big, { x: x + 0.1, y: y + 0.1, w: w - 0.2, h: 0.65, fontFace: "Cambria", fontSize: 34, bold: true, color, align: "left", valign: "middle", margin: 0, isTextBox: true, objectName: name + " value" });
  s.addText(label, { x: x + 0.1, y: y + 0.78, w: w - 0.2, h: 0.75, fontSize: 12, color: C.text1, align: "left", valign: "top", margin: 0, isTextBox: true, objectName: name + " label" });
};
const content = (title, notes, section) => {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
};

// ------------------------------------------------------------------ 1 title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("Plantify", { x: 0.7, y: 1.35, w: 8.6, h: 1.0, fontFace: "Cambria", fontSize: 54, bold: true, color: C.background1, margin: 0, isTextBox: true, objectName: "Title" });
s.addText("Plant-disease recognition that says when it is not sure", { x: 0.7, y: 2.4, w: 8.6, h: 0.95, fontSize: 24, color: C.accent2, margin: 0, isTextBox: true, objectName: "Subtitle" });
s.addText("14 crops | 36 classes | ViT-B/16 + MobileNetV2 (custom CNN archived) | evidence-grounded assistant", { x: 0.7, y: 3.5, w: 8.6, h: 0.7, fontSize: 16, color: C.background2, margin: 0, isTextBox: true, objectName: "Scope line" });
s.addText("Final-year project, status 16 Nov 2026. Every number in this deck is a measured result; limitations are on the slides.", { x: 0.7, y: 4.5, w: 8.6, h: 0.6, fontSize: 13, color: C.background2, margin: 0, isTextBox: true, objectName: "Honesty line" });
s.addNotes("Opening message: this project reports what it measured, including what it did not achieve. The 90 % general real-world accuracy target was NOT reached.");

// ------------------------------------------------------------------ 2 what it does
s = content("What Plantify does", "One photo in; a decision with reasons out. The three-state result is the core idea: confirm only what is reliable.", "Introduction");
const rows = [
  ["Check the photo", "Quality, then a zero-shot plant-presence test (CLIP). Not a plant or too blurry: REJECTED."],
  ["Predict with two models", "ViT-B/16 (primary) and MobileNetV2 (secondary); their agreement is shown. The custom CNN is archived."],
  ["Decide: CONFIRMED / UNCERTAIN / REJECTED", "Calibrated confidence plus two safety gates. Uncertain results never get a treatment plan."],
  ["Explain with cited evidence", "Grad-CAM / attention maps and verbatim knowledge-base passages with file and section."],
];
rows.forEach((r, i) => {
  const y = 1.3 + i * 0.98;
  card(s, 0.6, y, 8.8, 0.88, "Row " + (i + 1));
  s.addShape(pres.shapes.OVAL, { x: 0.8, y: y + 0.21, w: 0.46, h: 0.46, fill: { color: C.accent1 }, line: { color: C.accent1, width: 0 }, objectName: "Number " + (i + 1) });
  s.addText(String(i + 1), { x: 0.8, y: y + 0.21, w: 0.46, h: 0.46, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Number text " + (i + 1) });
  s.addText(r[0], { x: 1.5, y: y + 0.06, w: 7.7, h: 0.32, fontSize: 16, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Row title " + (i + 1) });
  s.addText(r[1], { x: 1.5, y: y + 0.38, w: 7.7, h: 0.48, fontSize: 13, color: C.text1, margin: 0, isTextBox: true, objectName: "Row text " + (i + 1) });
});

// ------------------------------------------------------------------ 3 architecture
pres.addSection({ title: "System" });
s = content("Architecture", "React front end, Flask back end, local models and a local vector store. No cloud API key is needed. Both endpoints share one decision rule.", "System");
const boxes = [
  ["React (Vite)", "Detect, Camera, Models, Assistant, History"],
  ["Flask API", "one inference lock, GPU-budgeted model cache, fail-closed gates"],
  ["Models + CLIP", "ViT-B/16 + MobileNetV2, temperature scaling, crop gate"],
  ["Knowledge base", "36 documents, Qdrant (local), bge-small embeddings"],
];
boxes.forEach((b, i) => {
  const x = 0.6 + i * 2.28;
  card(s, x, 1.5, 2.0, 1.9, "Box " + (i + 1), i % 2 ? C.background2 : C.background2);
  s.addText(b[0], { x: x + 0.12, y: 1.62, w: 1.76, h: 0.5, fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true, objectName: "Box title " + (i + 1) });
  s.addText(b[1], { x: x + 0.12, y: 2.15, w: 1.76, h: 1.1, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Box text " + (i + 1) });
  if (i < 3) s.addText(">", { x: x + 2.0, y: 2.15, w: 0.28, h: 0.5, fontSize: 22, bold: true, color: C.accent6, align: "center", margin: 0, isTextBox: true, objectName: "Arrow " + (i + 1) });
});
s.addText("Two endpoints, one rule: /api/disease/predict (one model) and /api/disease/analyze (two models + evidence). Assistant: keyword + GRU intent, scoped TF-IDF retrieval, verbatim cited sections.", { x: 0.6, y: 3.7, w: 8.8, h: 0.9, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Architecture note" });

// ------------------------------------------------------------------ 4 data
pres.addSection({ title: "Evidence" });
s = content("Data and leakage control", "The sealed set was frozen before the models were final and opened once. The development set is NOT independent.", "Evidence");
stat(s, 0.6, 1.4, 2.1, "95,440", "files hashed and decoded; 0 unreadable", C.accent1, "Files");
stat(s, 2.9, 1.4, 2.1, "2,263", "development photographs (not independent)", C.accent5, "Dev");
stat(s, 5.2, 1.4, 2.1, "2,555", "sealed test images, opened once; 3 evaluable classes", C.accent3, "Sealed");
stat(s, 7.5, 1.4, 1.9, "2,072", "new unsupported-crop photos, 19 crops", C.accent4, "Crops");
s.addText([
  { text: "Exact duplicates (SHA-256) and near-duplicate families (CLIP) stay inside one role.", options: { bullet: true, breakLine: true } },
  { text: "Whole vineyards held out together; laboratory images never used as field images.", options: { bullet: true, breakLine: true } },
  { text: "96 images of uncertain provenance quarantined, never used or deleted.", options: { bullet: true } },
], { x: 0.6, y: 3.3, w: 8.8, h: 1.6, fontSize: 15, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 6, isTextBox: true, objectName: "Controls" });

// ------------------------------------------------------------------ 5 lab vs field (chart)
s = content("Lab accuracy vs. field accuracy", "Same models (the archived custom CNN is kept here for the record). Left group: PlantVillage test (laboratory). Middle: the original models on real photographs. Right: after fine-tuning on field data (development set, v3).", "Evidence");
s.addChart(pres.charts.BAR, [
  { name: "Laboratory (PlantVillage test)", labels: ["ViT-B/16", "MobileNetV2", "Custom CNN"], values: [99.07, 98.15, 96.25] },
  { name: "Original models on real photographs", labels: ["ViT-B/16", "MobileNetV2", "Custom CNN"], values: [43.1, 19.5, 11.6] },
  { name: "Fine-tuned v3, development set", labels: ["ViT-B/16", "MobileNetV2", "Custom CNN"], values: [76.5, 70.9, 33.3] },
], { x: 0.6, y: 1.3, w: 8.8, h: 3.8, barDir: "col", barGrouping: "clustered", chartColors: ["3F7D4E", "B3402E", "D98E04"],
  showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: "1B2B22", showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: "1B2B22", dataLabelFormatCode: "0.0",
  valAxisMaxVal: 110, valAxisMinVal: 0, valAxisLabelColor: "6B7A72", catAxisLabelColor: "1B2B22", catAxisLabelFontSize: 12, valGridLine: { color: "DDE5DA", size: 0.5 }, catGridLine: { style: "none" },
  showTitle: true, title: "Accuracy (%)", titleFontSize: 12, titleColor: "1B2B22" });

// ------------------------------------------------------------------ 6 headline results
s = content("Where the 90 % target stands", "None of the real-world classification metrics reaches 90 %. The sealed-set 92.1 % covers only three grape classes and Black rot recall is 61 %.", "Evidence");
stat(s, 0.6, 1.35, 2.7, "76.5 %", "ViT v3 accuracy, development (CI 74.7-78.2); macro-F1 0.75", C.accent4, "ViT v3");
stat(s, 3.45, 1.35, 2.7, "79.1 %", "best candidate: ViT v2+v3 vote; macro-F1 0.77", C.accent4, "Vote");
stat(s, 6.3, 1.35, 3.1, "92.1 %", "sealed set, ViT v3 - 3 grape classes only; Black rot recall 61 %", C.accent3, "Sealed");
card(s, 0.6, 3.1, 8.8, 2.0, "Reading box");
s.addText([
  { text: "Not reached, and not claimed: ", options: { bold: true, color: "B3402E" } },
  { text: "general real-world accuracy of 90 %. Only 4 of 29 classes reach F1 0.90 on the development set.", options: { breakLine: true } },
  { text: "Where 90 % holds: ", options: { bold: true, color: "3F7D4E" } },
  { text: "accuracy among CONFIRMED results (97.4 %), but only 13.6 % of photographs are confirmed.", options: { breakLine: true } },
  { text: "Why the gap: ", options: { bold: true, color: "1F3D2B" } },
  { text: "look-alike lesions, source shift (20-35 points between sources) and no field data for several classes; label noise explains at most about 2.7 points." },
], { x: 0.8, y: 3.2, w: 8.4, h: 1.8, fontSize: 14, color: C.text1, margin: 0, valign: "middle", paraSpaceAfter: 8, isTextBox: true, objectName: "Reading text" });

// ------------------------------------------------------------------ 7 selective accuracy (chart)
s = content("Accuracy, coverage, uncertainty", "ViT v3, thresholds chosen on validation data only, applied to the development set. The deployed rule is more conservative than any bar: it must also keep false confirmation of unsupported photographs low.", "Evidence");
s.addChart(pres.charts.BAR, [{ name: "Accuracy among covered photographs (%)", labels: ["56.6 % covered", "47.0 % covered", "31.5 % covered", "15.1 % covered", "13.6 % (deployed)"], values: [88.4, 90.9, 94.0, 96.2, 97.4] }], {
  x: 0.6, y: 1.3, w: 5.6, h: 3.8, barDir: "col", chartColors: ["3F7D4E"], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: "1B2B22", dataLabelFormatCode: "0.0",
  valAxisMinVal: 80, valAxisMaxVal: 100, valAxisLabelColor: "6B7A72", catAxisLabelColor: "1B2B22", catAxisLabelFontSize: 11, valGridLine: { color: "DDE5DA", size: 0.5 }, catGridLine: { style: "none" },
  showTitle: true, title: "Accuracy among covered (%)", titleFontSize: 12, titleColor: "1B2B22" });
card(s, 6.4, 1.3, 3.0, 3.8, "Policy card");
s.addText([
  { text: "CONFIRMED", options: { bold: true, color: "3F7D4E", breakLine: true } },
  { text: "reliable enough to show a diagnosis and treatment guidance", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "UNCERTAIN", options: { bold: true, color: "D98E04", breakLine: true } },
  { text: "candidates shown, no treatment plan", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "REJECTED", options: { bold: true, color: "B3402E", breakLine: true } },
  { text: "bad photo or not a plant: no diagnosis" },
], { x: 6.55, y: 1.45, w: 2.7, h: 3.5, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Policy text" });

// ------------------------------------------------------------------ 8 safety gates (chart)
pres.addSection({ title: "Safety" });
s = content("Safety gates: helpful, not complete", "False CONFIRMED on test halves, ViT v3. The independent set is 962 photographs of 9 crops the gate never saw and whose names are not in its vocabulary. Unsupported conditions of supported crops cannot be fixed by a gate (apple scab is read as cedar apple rust).", "Safety");
s.addChart(pres.charts.BAR, [
  { name: "Before gates", labels: ["Unseen unsupported crops", "Old set: unsupported crops", "Unrelated photographs", "Unsupported conditions"], values: [2.2, 1.2, 1.5, 6.2] },
  { name: "After gates", labels: ["Unseen unsupported crops", "Old set: unsupported crops", "Unrelated photographs", "Unsupported conditions"], values: [0.8, 0.7, 0.7, 4.4] },
], { x: 0.6, y: 1.3, w: 5.9, h: 3.8, barDir: "col", barGrouping: "clustered", chartColors: ["B3402E", "3F7D4E"], showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: "1B2B22", showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10,
  dataLabelColor: "1B2B22", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 7.5, valAxisLabelColor: "6B7A72", catAxisLabelColor: "1B2B22", catAxisLabelFontSize: 10, valGridLine: { color: "DDE5DA", size: 0.5 }, catGridLine: { style: "none" },
  showTitle: true, title: "False CONFIRMED (%)", titleFontSize: 12, titleColor: "1B2B22" });
card(s, 6.7, 1.3, 2.7, 3.8, "Gate card");
s.addText([
  { text: "Two gates, veto only", options: { bold: true, color: "1F3D2B", breakLine: true } },
  { text: "A: CLIP crop agreement", options: { breakLine: true } },
  { text: "B: similarity to training images of the predicted class", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Cost: development coverage 16.7 % to 13.6 %; accuracy among confirmed 95.5 % to 97.4 %.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Threshold tau unchanged.", options: { bold: true } },
], { x: 6.85, y: 1.45, w: 2.4, h: 3.5, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Gate text" });

// ------------------------------------------------------------------ 9 weak classes
s = content("Why some classes stay weak", "We diagnosed instead of retraining: the expected gain is a few points at most and could not be measured honestly, because the sealed set is consumed and the development set is not independent.", "Safety");
const weak = [
  ["Gray leaf spot", "Recall 30 %. 22 of 28 errors are northern leaf blight; more confident when wrong (0.80 vs 0.75). Paper figures found among the images."],
  ["Tomato leaf spots", "Early blight, Septoria, bacterial spot confuse each other; recall differs 20-35 points between sources."],
  ["Grape black rot", "92 % on web photos, 61 % on Portuguese vineyards: a different country, camera and label granularity."],
];
weak.forEach((w, i) => {
  const x = 0.6 + i * 2.97;
  card(s, x, 1.4, 2.8, 2.6, "Weak " + (i + 1));
  s.addText(w[0], { x: x + 0.15, y: 1.52, w: 2.5, h: 0.4, fontSize: 16, bold: true, color: C.accent4, margin: 0, isTextBox: true, objectName: "Weak title " + (i + 1) });
  s.addText(w[1], { x: x + 0.15, y: 1.98, w: 2.5, h: 1.9, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Weak text " + (i + 1) });
});
s.addText("About 1 % of the data are stock photographs or figures; confident disagreements with the label are 2.7 % of the development set. Not the dominant cause.", { x: 0.6, y: 4.2, w: 8.8, h: 0.7, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Weak footer" });

// ------------------------------------------------------------------ 10 RAG
pres.addSection({ title: "Assistant" });
s = content("The assistant, evaluated separately", "The assistant generates nothing: it returns verbatim cited sections. Sets H3 and H5 were written before running and were run once each. Intervals are wide because the sets are small.", "Assistant");
stat(s, 0.6, 1.35, 2.1, "93.3 %", "answer correct, H3 (n = 30)", C.accent1, "H3");
stat(s, 2.9, 1.35, 2.1, "91.7 %", "answer correct, H5 (n = 12)", C.accent1, "H5");
stat(s, 5.2, 1.35, 2.1, "100 %", "citations verbatim (49/49 and 17/17)", C.accent1, "Cite");
stat(s, 7.5, 1.35, 1.9, "67 %", "missing information refused (8/12; was 0/12)", C.accent4, "Missing");
s.addText([
  { text: "Section selection is only 67-83 %; spelling repair fixes small typos only.", options: { bullet: true, breakLine: true } },
  { text: "Knowledge base compared with 27 external pages (23 of 24 diseases): 10 agree, 8 partly, 5 disagree on a specific claim; tomato early blight unreadable.", options: { bullet: true, breakLine: true } },
  { text: "Project-authored knowledge base, no agronomist review, no dosages by design.", options: { bullet: true } },
], { x: 0.6, y: 3.3, w: 8.8, h: 1.8, fontSize: 14, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 6, isTextBox: true, objectName: "RAG notes" });

// ------------------------------------------------------------------ 11 defects found
pres.addSection({ title: "Quality" });
s = content("What verification found and fixed", "Each of these was found by comparing the running system with what had been measured, not by the existing tests.", "Quality");
const defects = [
  ["Served is not evaluated", "MobileNetV2 v3 / CNN v3 were served on a different view than their thresholds were fitted on (confidence off by up to 0.26). Now exact on 60 real requests."],
  ["Phone photos analysed sideways", "EXIF orientation was never applied. Fixed and tested for all 7 orientations."],
  ["Evidence hidden in the page", "Cited passages were not displayed for confirmed v3 results. Found by the real-browser test."],
  ["Unanswerable questions answered", "Related but irrelevant text was returned. A tested answerability check now refuses 8 of 12."],
];
defects.forEach((d, i) => {
  const col = i % 2, row = Math.floor(i / 2);
  const x = 0.6 + col * 4.5, y = 1.4 + row * 1.75;
  card(s, x, y, 4.3, 1.6, "Defect " + (i + 1));
  s.addText(d[0], { x: x + 0.15, y: y + 0.1, w: 4.0, h: 0.35, fontSize: 15, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Defect title " + (i + 1) });
  s.addText(d[1], { x: x + 0.15, y: y + 0.5, w: 4.0, h: 1.05, fontSize: 12.5, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Defect text " + (i + 1) });
});

// ------------------------------------------------------------------ 11b final run experiments
s = content("Final run: controlled experiments", "Each run starts from the same checkpoint and trains 4 (MobileNetV2) or 1 (ViT) more epoch(s); the control run changes nothing else. Single seed; the 95% interval of an accuracy over 2,263 images is about +-1.9 points. Development set: NOT independent. Nothing was adopted; the 90% target was not reached.", "Quality");
s.addChart(pres.charts.BAR, [
  { name: "Development-set accuracy (%)", labels: ["MNv2 baseline", "MNv2 control", "strong aug", "balanced sampler", "one-cycle lr", "regularised", "gentle backbone", "ViT baseline", "ViT control", "ViT regularised"],
    values: [70.9, 71.1, 68.0, 68.7, 69.6, 71.1, 70.5, 76.4, 78.3, 78.0] },
], { x: 0.5, y: 1.25, w: 9.0, h: 2.9, barDir: "col", chartColors: ["3F7D4E"], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: "1B2B22", dataLabelFormatCode: "0.0",
  valAxisMaxVal: 100, valAxisMinVal: 50, valAxisLabelColor: "6B7A72", catAxisLabelColor: "1B2B22", catAxisLabelFontSize: 9, valGridLine: { color: "DDE5DA", size: 0.5 }, catGridLine: { style: "none" } });
s.addText([
  { text: "No MobileNetV2 factor beat its control; the two ViT runs differ from the baseline by less than the noise and disagree in sign on a second development set.", options: { bullet: true, breakLine: true } },
  { text: "Best measured development accuracy 76-78 % (ViT): the gap to 90 % is about 12-14 points. Needs new expert-labelled photographs and a new sealed set.", options: { bullet: true } },
], { x: 0.6, y: 4.2, w: 8.8, h: 1.1, fontSize: 13, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 4, isTextBox: true, objectName: "Experiment notes" });

// ------------------------------------------------------------------ 12 QA
s = content("Application QA", "Real backend, real checkpoints, real photographs; headless Edge over the DevTools protocol. Counts of the final test runs are in docs/ACCURACY_REPORT.md section S6.", "Quality");
stat(s, 0.6, 1.35, 2.1, "166", "real-browser checks: 31 + 59 + 58 + 18 suites", C.accent1, "B1");
stat(s, 2.9, 1.35, 2.1, "0", "5xx in 36 concurrent + 15x repeated requests", C.accent1, "B2");
stat(s, 5.2, 1.35, 2.1, "216/216", "RAG answers grounded, scoped, cited (each model)", C.accent1, "B3");
stat(s, 7.5, 1.35, 1.9, "467", "tests passing: pytest 381 + Vitest 86", C.accent1, "B4");
s.addText([
  { text: "Upload, emulated camera, history, feedback, Grad-CAM, model comparison, mobile layout and error handling covered.", options: { bullet: true, breakLine: true } },
  { text: "Not tested: a physical phone or webcam; only headless Edge was used.", options: { bullet: true, breakLine: true } },
  { text: "The earlier Vitest timing failure could not be reproduced; the longer async timeout is a mitigation, not a proven fix.", options: { bullet: true } },
], { x: 0.6, y: 3.3, w: 8.8, h: 1.8, fontSize: 14, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 6, isTextBox: true, objectName: "QA notes" });

// ------------------------------------------------------------------ 13 limits + next
s = pres.addSlide({ masterName: "CLOSE_DARK", sectionTitle: "Quality" });
s.addText("Limits and next steps", { x: 0.7, y: 0.45, w: 8.6, h: 0.8, fontFace: "Cambria", fontSize: 34, bold: true, color: C.background1, margin: 0, isTextBox: true, objectName: "Close title" });
s.addText([
  { text: "Limits", options: { bold: true, color: "97BC62", fontSize: 18, breakLine: true } },
  { text: "General real-world accuracy below 90 %; 33 of 36 classes have no independent field test.", options: { bullet: true, breakLine: true } },
  { text: "Most photographs end UNCERTAIN; false confirmation is reduced, not zero.", options: { bullet: true, breakLine: true } },
  { text: "Knowledge base not expert-reviewed; no physical-phone test.", options: { bullet: true } },
], { x: 0.7, y: 1.4, w: 4.2, h: 3.4, fontSize: 14, color: C.background2, margin: 0, valign: "top", paraSpaceAfter: 8, isTextBox: true, objectName: "Limits" });
s.addText([
  { text: "Next", options: { bold: true, color: "97BC62", fontSize: 18, breakLine: true } },
  { text: "60+ expert-labelled photos per class from 2+ farms, and a new sealed set.", options: { bullet: true, breakLine: true } },
  { text: "Classes for unsupported conditions; retrain, re-fit thresholds, evaluate once.", options: { bullet: true, breakLine: true } },
  { text: "Agronomist review; real-device camera tests; production server.", options: { bullet: true } },
], { x: 5.1, y: 1.4, w: 4.2, h: 3.4, fontSize: 14, color: C.background2, margin: 0, valign: "top", paraSpaceAfter: 8, isTextBox: true, objectName: "Next" });
s.addNotes("Close on the honest message: a system that knows what it does not know, with every limit measured and stated.");

(async () => {
  const out = path.join(__dirname, "Plantify_Final_Presentation.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
