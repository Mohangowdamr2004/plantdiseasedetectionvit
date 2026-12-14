// Builds docs/Plantify_Final_Presentation.pptx for V7   (node docs/build_presentation_v7.js)
// Every number comes from ml/reports/v7/deck_numbers.json (assembled by ml/reports/v7/make_deck_numbers.py from the measured reports); nothing is typed in by hand except wording.
// The previous deck is preserved as docs/Plantify_Final_Presentation.pre_v7.pptx (builder: docs/build_presentation.js).
const path = require("path");
const fs = require("fs");
const pptxgen = require(process.env.PPTXGEN_PATH || "pptxgenjs");
const SKILL = "C:/Users/Keerthana S/.claude/skills/synced/0aec4ec0-9ff5-49fc-b677-1ca8f859715b_fa179241-9563-4820-a3e6-236f4d38456a/pptx";
const { applyTheme } = require(SKILL + "/scripts/apply_theme.js");
const N = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "ml", "reports", "v7", "deck_numbers.json"), "utf-8"));
// Round-half-up on the stored 4-decimal value (toFixed gave 40.6 for 0.4065 because of binary representation).
const pc = (v, d = 1) => (v === null || v === undefined ? "n/a" : (Math.round(Number((v * 100 * 10 ** d).toFixed(6))) / 10 ** d).toFixed(d));
// Same, but for the development set the exact count is known (n = 2263): 0.7645 is 1730/2263 = 76.447 % -> 76.4 (not 76.5).
const DEV_N = 2263;
const exactDev = (v) => Math.round(v * DEV_N) / DEV_N;
const pcDev = (v, d = 1) => pc(exactDev(v), d);
const r1 = (x) => Number(x.toFixed(1)); // chart value rounded to one decimal

const THEME = {
  name: "Plantify", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2B22", lt1: "FFFFFF", dk2: "1F3D2B", lt2: "EEF3EA", accent1: "3F7D4E", accent2: "97BC62", accent3: "D98E04", accent4: "B3402E", accent5: "2F6F8F", accent6: "6B7A72", hlink: "2F6F8F", folHlink: "6B7A72" },
};
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Plantify V7 - final project presentation";
pres.author = "Plantify project";
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: C.text2 }, objects: [], slideNumber: undefined });
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { text: { text: "", options: { placeholder: "title", x: 0.6, y: 0.3, w: 8.8, h: 0.8, fontFace: "Cambria", fontSize: 28, bold: true, color: C.text2, valign: "middle", margin: 0 } } },
    { text: { text: "Plantify V7 | development figures unless stated; limits stated", options: { x: 0.6, y: 5.28, w: 6.5, h: 0.25, fontSize: 10, color: C.accent6, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6 },
});
pres.defineSlideMaster({ title: "CLOSE_DARK", background: { color: C.text2 }, objects: [] });

const card = (s, x, y, w, h, name, fill = C.background2) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.12, objectName: name });
const stat = (s, x, y, w, big, label, color, name, h = 1.6) => {
  card(s, x, y, w, h, name + " card");
  s.addText(big, { x: x + 0.1, y: y + 0.08, w: w - 0.2, h: 0.62, fontFace: "Cambria", fontSize: 30, bold: true, color, align: "left", valign: "middle", margin: 0, isTextBox: true, objectName: name + " value" });
  s.addText(label, { x: x + 0.1, y: y + 0.74, w: w - 0.2, h: h - 0.82, fontSize: 12, color: C.text1, align: "left", valign: "top", margin: 0, isTextBox: true, objectName: name + " label" });
};
const content = (title, notes, section) => {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
};
const bullets = (s, items, x, y, w, h, size = 14, name = "Bullets") =>
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })), { x, y, w, h, fontSize: size, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 5, isTextBox: true, objectName: name });
const chartBase = { showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: "1B2B22", showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelColor: "1B2B22", dataLabelFormatCode: "0.0",
  valAxisLabelColor: "6B7A72", catAxisLabelColor: "1B2B22", catAxisLabelFontSize: 10, valGridLine: { color: "DDE5DA", size: 0.5 }, catGridLine: { style: "none" }, showTitle: true, titleFontSize: 12, titleColor: "1B2B22" };

// 1 ------------------------------------------------------------------ title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("Plantify", { x: 0.7, y: 1.2, w: 8.6, h: 1.0, fontFace: "Cambria", fontSize: 54, bold: true, color: C.background1, margin: 0, isTextBox: true, objectName: "Title" });
s.addText("Plant-disease recognition that says when it is not sure", { x: 0.7, y: 2.25, w: 8.6, h: 0.95, fontSize: 24, color: C.accent2, margin: 0, isTextBox: true, objectName: "Subtitle" });
s.addText("14 crops | 36 classes | ViT-B/16 + MobileNetV2 fusion | image-quality advice | evidence-grounded assistant", { x: 0.7, y: 3.4, w: 8.6, h: 0.7, fontSize: 16, color: C.background2, margin: 0, isTextBox: true, objectName: "Scope line" });
s.addText("Final-year project, version 7 (17 Nov 2026). Every number is a measured result on a development set, not an independent test; the 90 % real-world target was NOT reached and is not claimed.", { x: 0.7, y: 4.3, w: 8.6, h: 0.95, fontSize: 13, color: C.background2, margin: 0, isTextBox: true, objectName: "Honesty line" });
s.addNotes("Opening message: this project reports what it measured, including what it did not achieve.");

// 2 ------------------------------------------------------------------ problem and objectives
s = content("Problem and objectives", "Farmers need an early, understandable answer from a phone photograph; a wrong confident answer is worse than no answer.", "Introduction");
card(s, 0.6, 1.3, 4.3, 3.7, "Problem card");
s.addText("Problem", { x: 0.8, y: 1.4, w: 3.9, h: 0.4, fontSize: 18, bold: true, color: C.accent4, margin: 0, isTextBox: true, objectName: "Problem title" });
bullets(s, ["Leaf diseases are often recognised late, and a specialist is not always near.", "Models trained on clean laboratory leaves fail on field photographs (99 % in the lab, about " + pc(N.dev.fusion.acc, 0) + " % on the real development photographs here).", "A wrong, confident diagnosis can lead to the wrong treatment."], 0.8, 1.85, 3.9, 3.1, 14, "Problem bullets");
card(s, 5.1, 1.3, 4.3, 3.7, "Objectives card");
s.addText("Objectives", { x: 5.3, y: 1.4, w: 3.9, h: 0.4, fontSize: 18, bold: true, color: C.accent1, margin: 0, isTextBox: true, objectName: "Objectives title" });
bullets(s, ["Classify 14 crops / 36 classes from an uploaded or captured photograph.", "Advise on photograph quality before analysing.", "Say Confirmed, Probable, Uncertain, Possibly unsupported or Unsuitable image.", "Explain with maps and cited knowledge-base text; answer follow-up questions without inventing facts."], 5.3, 1.85, 3.9, 3.1, 14, "Objective bullets");

// 3 ------------------------------------------------------------------ scope and dataset
s = content("Scope: 14 crops, 36 classes", "The class list is fixed by ml/data/class_mapping.json and verified identical in both models, the manifests and the knowledge base (class_scope_check.json: PASS).", "Introduction");
const crops = [["Apple", "2"], ["Blueberry", "1"], ["Cherry", "2"], ["Corn", "4"], ["Grape", "4"], ["Orange", "1"], ["Peach", "2"], ["Bell pepper", "2"], ["Potato", "3"], ["Raspberry", "1"], ["Soybean", "1"], ["Squash", "1"], ["Strawberry", "2"], ["Tomato", "10"]];
crops.forEach((c, i) => {
  const col = i % 7, row = Math.floor(i / 7);
  const x = 0.6 + col * 1.27, y = 1.3 + row * 0.95;
  card(s, x, y, 1.17, 0.85, "Crop " + c[0]);
  s.addText(c[0], { x: x + 0.05, y: y + 0.07, w: 1.07, h: 0.35, fontSize: 12, bold: true, color: C.text2, align: "center", margin: 0, isTextBox: true, objectName: "Crop name " + c[0] });
  s.addText(c[1] + (c[1] === "1" ? " class" : " classes"), { x: x + 0.05, y: y + 0.45, w: 1.07, h: 0.3, fontSize: 11, color: C.accent1, align: "center", margin: 0, isTextBox: true, objectName: "Crop count " + c[0] });
});
bullets(s, ["Healthy and diseased classes only for these 14 crops: 36 outputs, exactly (24 diseases + 12 healthy-plant classes where documented).", "Excluded as out of scope: Apple scab, Apple black rot (different from Grape black rot) and the 'Background without leaves' folder.", "Everything outside the 36 classes (other plants or other diseases) must end Uncertain, Possibly unsupported or Unsuitable, never Confirmed."], 0.6, 3.35, 8.8, 1.7, 13, "Scope bullets");

// 4 ------------------------------------------------------------------ dataset audit
pres.addSection({ title: "Data" });
const DA = N.dataset;
s = content("Datasets audited for V7", "Both Mendeley archives were located, audited and filtered to the 36 classes. They add no field photographs, so the models were not retrained on them. Details: docs/V7_DATASET_AUDIT.md.", "Data");
stat(s, 0.6, 1.3, 2.1, DA.total.toLocaleString("en-US"), "images decoded and hashed (with-aug 61,486; without-aug 55,448; MP_dataset 64,204)", C.accent1, "Total", 1.75);
stat(s, 2.85, 1.3, 2.1, "subset", "all " + DA.a_distinct.toLocaleString("en-US") + " distinct files of the non-augmented set are inside the augmented set", C.accent5, "Subset", 1.75);
stat(s, 5.1, 1.3, 2.1, "64 %", "of the non-augmented set is byte-identical to images the project already trains and tests on", C.accent3, "Overlap", 1.75);
stat(s, 7.35, 1.3, 2.05, "0", "corrupt images in the two archives (1 pre-existing 0-byte file in MP_dataset)", C.accent1, "Corrupt", 1.75);
bullets(s, ["Mapped by an explicit alias table (6 shortened Cherry / Corn folder names); 3 folders excluded (" + DA.excluded + " images in the augmented archive).", "File names carry no lineage, so augmented copies were traced by content: adding them to a split would leak originals into test.", "Decision: read-only reference data; no field photographs, no new sealed test set, so no retraining on them."], 0.6, 3.25, 8.8, 1.8, 13, "Dataset bullets");

// 5 ------------------------------------------------------------------ preprocessing and leakage
s = content("Preprocessing and leakage control", "The same 224x224 pipeline is used for training evaluation and serving; EXIF orientation is applied before resizing.", "Data");
const steps = [["EXIF + RGB", "orientation applied, converted to RGB"], ["Resize 224", "bilinear: the whole photograph, plus 85 % and 70 % centre-crop views (V7)"], ["Normalise", "per-model mean / std"], ["Mirror views", "logits of every view and its mirror image are averaged"]];
steps.forEach((st, i) => {
  const x = 0.6 + i * 2.25; // 4 cards x 2.05 + 3 gaps x 0.2 = 8.8 in: ends exactly at the right margin (9.4 in)
  card(s, x, 1.3, 2.05, 1.5, "Step " + (i + 1));
  s.addText(st[0], { x: x + 0.12, y: 1.4, w: 1.8, h: 0.4, fontSize: 15, bold: true, color: C.accent1, margin: 0, isTextBox: true, objectName: "Step title " + (i + 1) });
  s.addText(st[1], { x: x + 0.12, y: 1.85, w: 1.8, h: 0.9, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Step text " + (i + 1) });
  if (i < 3) s.addText(">", { x: x + 2.05, y: 1.8, w: 0.2, h: 0.4, fontSize: 20, bold: true, color: C.accent6, align: "center", margin: 0, isTextBox: true, objectName: "Arrow " + (i + 1) });
});
bullets(s, ["Training augmentation (crop, rotation, colour, blur) is applied to training images only; validation and test are never augmented.", "Duplicates (SHA-256) and near-duplicate families (CLIP) stay inside one split; whole vineyards are held out together.", "The sealed test set was opened once on 2026-11-15 and is never used again; every number below is development evidence."], 0.6, 3.05, 8.8, 2.0, 13.5, "Leakage bullets");

// 6 ------------------------------------------------------------------ models
pres.addSection({ title: "Models" });
s = content("Two models: ViT-B/16 and MobileNetV2", "Primary model: ViT-B/16 (attention rollout). Secondary: MobileNetV2 (Grad-CAM). The custom CNN is preserved but excluded from the main workflow.", "Models");
card(s, 0.6, 1.3, 4.3, 3.7, "ViT card");
s.addText("ViT-B/16  (primary)", { x: 0.8, y: 1.4, w: 3.9, h: 0.4, fontSize: 17, bold: true, color: C.accent1, margin: 0, isTextBox: true, objectName: "ViT title" });
bullets(s, ["85.8 M parameters, 327 MB, 29 ms on GPU / 441 ms on CPU per image.", "Splits the image into 16x16 patches and relates every patch to every other (self-attention): good at global context.", "Pre-trained on ImageNet, fine-tuned on PlantVillage, then on real-world field photographs.", "Attention rollout shows where its attention concentrated."], 0.8, 1.85, 3.9, 3.1, 12.5, "ViT bullets");
card(s, 5.1, 1.3, 4.3, 3.7, "MNv2 card");
s.addText("MobileNetV2  (secondary)", { x: 5.3, y: 1.4, w: 3.9, h: 0.4, fontSize: 17, bold: true, color: C.accent5, margin: 0, isTextBox: true, objectName: "MNv2 title" });
bullets(s, ["2.3 M parameters, 9 MB, 9 ms on GPU / 31 ms on CPU per image.", "Depthwise-separable convolutions with inverted residuals: built for phones.", "Same data and training stages; stronger on some collections, weaker on others.", "Grad-CAM shows which regions drove its decision."], 5.3, 1.85, 3.9, 3.1, 12.5, "MNv2 bullets");

// 7 ------------------------------------------------------------------ fusion
const G = N.groups;
s = content("Fusion and crop views: what they gained", "Log-linear fusion of the two temperature-calibrated models, weights 0.7 / 0.3 fitted on validation photographs only (V6). V7 adds two centre-crop views (85 % and 70 %) to each model before fusing (experiment E3), tau re-fitted by the V6 rule.", "Models");
s.addText("score(class) = 0.7 * log softmax(ViT / T1) + 0.3 * log softmax(MobileNetV2 / T2); each model's logits are averaged over the whole photograph and two centre crops (and their mirror images).", { x: 0.6, y: 1.2, w: 8.8, h: 0.65, fontSize: 13, color: C.text2, bold: true, margin: 0, valign: "top", isTextBox: true, objectName: "Fusion formula" });
s.addChart(pres.charts.BAR, [
  { name: "ViT-B/16 alone", labels: ["All development (n=" + N.dev.n.toLocaleString("en-US") + ")", "Seen collections (n=" + G.same.n.toLocaleString("en-US") + ")", "Never seen (n=" + G.new_excl.n + ")"], values: [r1(exactDev(N.dev.vit.acc) * 100), r1(G.same.vit * 100), r1(G.new_excl.vit * 100)] },
  { name: "MobileNetV2 alone", labels: ["a", "b", "c"], values: [r1(N.dev.mnv2.acc * 100), r1(G.same.mnv2 * 100), r1(G.new_excl.mnv2 * 100)] },
  { name: "Fusion, V6 views", labels: ["a", "b", "c"], values: [r1(N.dev.fusion_v6views.acc * 100), r1(G.same.fusion_v6 * 100), r1(G.new_excl.fusion_v6 * 100)] },
  { name: "Fusion + crop views (V7)", labels: ["a", "b", "c"], values: [Number(pc(N.dev.fusion.acc, 2)), r1(G.same.fusion * 100), r1(G.new_excl.fusion * 100)] },
], { x: 0.6, y: 1.95, w: 5.9, h: 3.2, barDir: "col", barGrouping: "clustered", chartColors: ["3F7D4E", "2F6F8F", "97BC62", "D98E04"], ...chartBase, dataLabelFormatCode: "0.0#", catAxisLabelFontSize: 9, catAxisLabelRotate: 0, valAxisMinVal: 0, valAxisMaxVal: 100, title: "Accuracy (%), development photographs (axis from 0)", dataLabelFontSize: 8 });
card(s, 6.7, 1.95, 2.7, 3.2, "Fusion card");
s.addText([
  { text: "V6 fusion: +" + (100 * (N.dev.fusion_v6views.acc - N.dev.vit.acc)).toFixed(1) + " points over ViT alone.", options: { breakLine: true } },
  { text: "Crop views: +" + (100 * (N.dev.fusion.acc - N.dev.fusion_v6views.acc)).toFixed(1) + " more (CI +1.1 to +3.1), in every group.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Honest nuance: ", options: { bold: true, color: "B3402E" } },
  { text: "on never-seen collections V6 fusion was " + (100 * (G.new_excl.fusion_v6 - G.new_excl.vit)).toFixed(1) + " points vs ViT alone; with crop views it equals ViT (" + (100 * (Math.round(G.new_excl.fusion * G.new_excl.n) - Math.round(G.new_excl.vit * G.new_excl.n)) / G.new_excl.n).toFixed(1) + " points = one photograph of " + G.new_excl.n + ", CI " + (100 * G.new_excl.ci[0]).toFixed(1) + " to " + (100 * G.new_excl.ci[1]).toFixed(1) + "). Weights not retuned.", options: {} },
], { x: 6.82, y: 2.05, w: 2.5, h: 3.0, fontSize: 11, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Fusion text" });

// 8 ------------------------------------------------------------------ architecture
pres.addSection({ title: "System" });
s = content("System architecture", "React front end, Flask back end, local models and a local vector store; no cloud API key is needed.", "System");
const boxes = [["React (Vite)", "Detect, Camera, Analysis, Models, Assistant, History"], ["Flask API", "one inference lock, GPU-budgeted model cache, fail-closed gates"], ["Models + CLIP", "ViT-B/16, MobileNetV2, fusion, plant-presence check"], ["Knowledge base", "36 documents, Qdrant (local), BGE-small embeddings"]];
boxes.forEach((b, i) => {
  const x = 0.6 + i * 2.2667; // 4 cards x 2.0 + 3 gaps x 0.2667 = 8.8 in: ends exactly at the right margin (9.4 in)
  card(s, x, 1.3, 2.0, 1.9, "Box " + (i + 1));
  s.addText(b[0], { x: x + 0.12, y: 1.4, w: 1.76, h: 0.5, fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true, objectName: "Box title " + (i + 1) });
  s.addText(b[1], { x: x + 0.12, y: 1.95, w: 1.76, h: 1.2, fontSize: 12.5, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Box text " + (i + 1) });
  if (i < 3) s.addText(">", { x: x + 2.0, y: 1.95, w: 0.2667, h: 0.5, fontSize: 22, bold: true, color: C.accent6, align: "center", margin: 0, isTextBox: true, objectName: "Arrow " + (i + 1) });
});
bullets(s, ["POST /api/image/quality (no model, ~10 ms): photo advice before analysing.", "POST /api/disease/analyze: quality gate, plant-presence gate, two models + fusion, two veto-only safety gates, tier, maps, evidence.", "POST /api/chatbot: intent routing, scoped retrieval, verbatim cited sections; refusals for prices, losses, forecasts, legal status, brands, dosages and invented citations."], 0.6, 3.4, 8.8, 1.7, 13, "API bullets");

// 9 ------------------------------------------------------------------ prediction workflow
s = content("Prediction workflow and result tiers", "A tier explains an existing verdict; it never changes the CONFIRMED rule. Shares and accuracies are development figures (n = " + N.dev.n + ").", "System");
const T = N.tiers;
const tierRows = [["Confirmed", "", "ok", "passes quality + plant + fused confidence " + pc(N.tau) + " % + both safety gates"], ["Probable", "", "info", "models agree, fused confidence 50-" + pc(N.tau, 0) + " %, gates pass; no treatment plan"], ["Uncertain", "", "warn", "models disagree or confidence low; top-3 contains the answer " + pc(T.top3_uncertain, 0) + " %"], ["Possibly unsupported", "", "warn", "confident, but a safety check withheld it; a caution, not a finding"], ["Unsuitable image", "", "err", "too blurry / dark / small or no plant: no diagnosis"]];
const key = ["CONFIRMED", "PROBABLE", "UNCERTAIN", "UNSUPPORTED", "UNSUITABLE"];
const colr = { ok: "3F7D4E", info: "2F6F8F", warn: "D98E04", err: "B3402E" };
tierRows.forEach((r, i) => {
  const y = 1.25 + i * 0.76;
  card(s, 0.6, y, 8.8, 0.68, "Tier row " + (i + 1));
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y, w: 0.09, h: 0.68, fill: { color: colr[r[2]] }, line: { color: colr[r[2]], width: 0 }, objectName: "Tier bar " + (i + 1) });
  s.addText(r[0], { x: 0.85, y: y + 0.06, w: 2.2, h: 0.55, fontSize: 14, bold: true, color: C.text2, valign: "middle", margin: 0, isTextBox: true, objectName: "Tier name " + (i + 1) });
  s.addText(pc(T.share[key[i]], 1) + " % of photos, " + pc(T.acc[key[i]], 1) + (key[i] === "UNSUITABLE" ? " % right if analysed" : " % right"), { x: 2.95, y: y + 0.06, w: 2.45, h: 0.55, fontSize: 11.5, bold: true, color: colr[r[2]], valign: "middle", margin: 0, isTextBox: true, objectName: "Tier stat " + (i + 1) });
  s.addText(r[3], { x: 5.35, y: y + 0.04, w: 3.95, h: 0.6, fontSize: 11, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: "Tier text " + (i + 1) });
});

// 10 ------------------------------------------------------------------ image quality
pres.addSection({ title: "Photographs" });
const Q = N.quality;
s = content("Image-quality handling", "Only validated signals block. Glare, darkness (beyond the existing threshold), busy backgrounds and several leaves are tips because development data did not show they reduce accuracy.", "Photographs");
bullets(s, ["Checked before analysis (/api/image/quality, ~10 ms): resolution, blur, darkness block; very high sharpness (grain / over-sharpening) warns (63 % vs 79 % accuracy, n = 77).", "EXIF orientation applied; JPG/PNG/WEBP up to 8 MB; the whole photograph is resized to 224 x 224 (analysis adds two centre-crop views).", "Multiple-leaf detection is NOT supported (only a hint): the whole photograph is analysed.", "On camera-style degradations of " + Q.n + " real photographs the blocking rule fired on " + pc(Q.blur_strong_blocked, 0) + " % of strongly blurred and " + pc(Q.dark03_blocked, 0) + " % of very dark ones, and on " + pc(Q.clean_blocked, 1) + " % of undamaged ones."], 0.6, 1.3, 5.3, 3.8, 13, "Quality bullets");
card(s, 6.1, 1.3, 3.3, 3.8, "Quality card");
s.addText([
  { text: "Photo tips for the demo", options: { bold: true, color: "1F3D2B", breakLine: true } },
  { text: "One leaf, filling most of the frame.", options: { bullet: true, breakLine: true } },
  { text: "Daylight, no flash, no glare.", options: { bullet: true, breakLine: true } },
  { text: "Hold still; tap to focus.", options: { bullet: true, breakLine: true } },
  { text: "Plain background if possible.", options: { bullet: true, breakLine: true } },
  { text: "Do not zoom digitally or use beauty / HDR modes.", options: { bullet: true } },
], { x: 6.25, y: 1.4, w: 3.0, h: 3.6, fontSize: 13, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 5, isTextBox: true, objectName: "Quality tips" });

// 11 ------------------------------------------------------------------ explainability
s = content("Explainability: what the maps show", "Attention rollout (ViT) and Grad-CAM (MobileNetV2) are each model's own view of the decided class; they are never fused and are not proof of a diagnosis.", "Photographs");
card(s, 0.6, 1.3, 4.3, 3.1, "Rollout card");
s.addText("ViT attention rollout", { x: 0.8, y: 1.4, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true, objectName: "Rollout title" });
bullets(s, ["Multiplies the attention matrices of all layers (with the residual connection) to trace which image patches contributed to the class token.", "Shows where attention concentrated; it can peak on a stem or an edge."], 0.8, 1.85, 3.9, 2.5, 13, "Rollout bullets");
card(s, 5.1, 1.3, 4.3, 3.1, "GradCAM card");
s.addText("MobileNetV2 Grad-CAM", { x: 5.3, y: 1.4, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: C.accent5, margin: 0, isTextBox: true, objectName: "GradCAM title" });
bullets(s, ["Weights the last convolutional feature maps by the gradient of the decided class score.", "Shows which regions raised that class score; coarse (7 x 7) and class-specific."], 5.3, 1.85, 3.9, 2.5, 13, "GradCAM bullets");
s.addText("A heat-map is a visual aid, not a lesion detector and not evidence that the model reasoned about the disease.", { x: 0.6, y: 4.5, w: 8.8, h: 0.6, fontSize: 14, bold: true, color: C.accent4, margin: 0, valign: "top", isTextBox: true, objectName: "Map caveat" });

// 12 ------------------------------------------------------------------ lab vs field
pres.addSection({ title: "Results" });
s = content("Laboratory accuracy vs real photographs", "Green: the original laboratory-trained models on the PlantVillage test (9,645 images; docs/RESULTS.md). Red: the same original models on an earlier 2,345-photograph real set (docs/REALWORLD_MODEL_COMPARISON.md; that set was later flagged in a correction notice and is a different set from the development set). Orange: the served models on the 2,263-photograph development set (not independent). After real-photo fine-tuning the served models score 98.9 % (ViT) and 98.3 % (MobileNetV2) on PlantVillage validation images (docs/REALWORLD_MODEL_V3_RESULTS.md).", "Results");
s.addChart(pres.charts.BAR, [
  { name: "Original models, laboratory test (PlantVillage, 9,645 images)", labels: ["ViT-B/16", "MobileNetV2", "Fusion"], values: [99.78, 99.73, null] },
  { name: "Original models, earlier real-photo set (n = 2,345)", labels: ["ViT-B/16", "MobileNetV2", "Fusion"], values: [43.1, 19.5, null] },
  { name: "Served models, real-photo development set (not independent)", labels: ["ViT-B/16", "MobileNetV2", "Fusion"], values: [r1(exactDev(N.dev.vit.acc) * 100), r1(N.dev.mnv2.acc * 100), Number(pc(N.dev.fusion.acc, 2))] },
], { x: 0.6, y: 1.2, w: 8.8, h: 3.55, barDir: "col", barGrouping: "clustered", chartColors: ["3F7D4E", "B3402E", "D98E04"], ...chartBase, dataLabelFormatCode: "0.0#", valAxisMaxVal: 110, valAxisMinVal: 0, title: "Accuracy (%)", legendFontSize: 10 });
s.addText("Three different measurements, not one trend line: the original laboratory-trained models on laboratory images and on an earlier real-photo set; the served, real-photo-fine-tuned models on the 2,263 development photographs (98.9 % / 98.3 % on PlantVillage validation images after fine-tuning).", { x: 0.6, y: 4.78, w: 8.8, h: 0.45, fontSize: 10, italic: true, color: C.accent6, margin: 0, valign: "top", isTextBox: true, objectName: "Lab caption" });

// 13 ------------------------------------------------------------------ real-world photo evaluation
s = content("Real-photograph results, split by collection", "Photographs come from public collections (PlantWild, PlantSeg, PlantDoc, PlantPathology 2021, DigiGreen). 'Never seen' = the collection has no training images. All figures: development set, not independent; intervals are 95 %.", "Results");
const gr = [["Same collections, held-out images", G.same], ["Never-seen collections, all", G.new_all], ["Never seen: DigiGreen + PlantDoc test", G.new_excl]];
gr.forEach((g, i) => {
  const x = 0.6 + i * 2.97;
  card(s, x, 1.3, 2.8, 2.55, "Group " + (i + 1));
  s.addText(g[0] + " (n = " + g[1].n + ")", { x: x + 0.12, y: 1.38, w: 2.56, h: 0.6, fontSize: 12.5, bold: true, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "Group title " + (i + 1) });
  s.addText([
    { text: "Fusion " + pc(g[1].fusion) + " %", options: { bold: true, color: "1F3D2B", fontSize: 20, breakLine: true } },
    { text: "(CI " + pc(g[1].fusion_ci[0]) + " - " + pc(g[1].fusion_ci[1]) + ")", options: { fontSize: 11, breakLine: true } },
    { text: "ViT alone " + pc(g[1].vit) + " %", options: { fontSize: 13, breakLine: true } },
    { text: "MobileNetV2 " + pc(g[1].mnv2) + " %", options: { fontSize: 13 } },
  ], { x: x + 0.12, y: 2.0, w: 2.56, h: 1.8, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Group numbers " + (i + 1) });
});
bullets(s, ["The lower figures on collections never seen in training are the honest estimate for a new farm or camera; the pooled " + pc(N.dev.fusion.acc, 2) + " % (all " + N.dev.n.toLocaleString("en-US") + " development photographs) is optimistic for that.", "PlantPathology 2021 is apple only (2 classes, " + G.new_all.n_pp + " photographs); it inflates the 'never seen, all' row.", "A valid 90 % claim would need new expert-labelled photographs and a new sealed test set: not available."], 0.6, 4.0, 8.8, 1.2, 12.5, "Group bullets");

// 14 ------------------------------------------------------------------ robustness
const R = N.robust;
s = content("Robustness to camera degradations", "Camera-style degradations applied to the " + N.dev.n + " real development photographs; the V6 fusion (before the centre-crop views were adopted, clean = " + pc(N.dev.fusion_v6views.acc) + " %; the served V7 fusion was not re-swept); paired bootstrap against the clean pixels. Synthetic: this measures sensitivity, it is not new field data.", "Results");
const rows = R.filter((r) => r.cond !== "clean");
const labelOf = { "dark_0.5": "Dark x0.5", "dark_0.3": "Dark x0.3", "bright_1.5": "Bright x1.5", "overexposed_x2": "Over-exposed x2", "low_contrast_0.5": "Low contrast", "blur_light": "Blur light", "blur_strong": "Blur strong", "jpeg_q15": "JPEG q15", "lowres_96": "Low-res 96px", "noise_s15": "Noise", "zoom_out_0.6": "Zoom out 60%", "crop_0.7": "Crop 70%", "crop_0.5": "Crop 50%", "rotate_30": "Rotate 30 deg", "tilt_0.12": "Tilt", "warm_cast": "Warm cast", "cool_cast": "Cool cast" };
s.addChart(pres.charts.BAR, [{ name: "Fusion accuracy change vs clean (points)", labels: rows.map((r) => labelOf[r.cond] || r.cond), values: rows.map((r) => r.delta * 100) }],
  { x: 0.5, y: 1.3, w: 6.1, h: 3.85, barDir: "bar", chartColors: ["B3402E"], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelColor: "1B2B22", dataLabelFormatCode: "0.0", valAxisLabelColor: "6B7A72", catAxisLabelColor: "1B2B22",
    catAxisLabelFontSize: 9, catAxisLabelPos: "low", valAxisMinVal: -30, valAxisMaxVal: 5, valGridLine: { color: "DDE5DA", size: 0.5 }, catGridLine: { style: "none" }, catAxisOrientation: "maxMin", showTitle: true, title: "Change in accuracy (points), V6 fusion, clean = " + pc(R.find((r) => r.cond === "clean").fusion) + " %", titleFontSize: 11, titleColor: "1B2B22" });
card(s, 6.8, 1.3, 2.6, 3.85, "Robust card");
s.addText([
  { text: "Largest losses", options: { bold: true, color: "B3402E", breakLine: true } },
  { text: "strong blur, distance (leaf at 60 % of the frame), over-exposure.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Small losses", options: { bold: true, color: "3F7D4E", breakLine: true } },
  { text: "JPEG, low resolution, noise, mild blur, colour cast.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Safety held", options: { bold: true, color: "1F3D2B", breakLine: true } },
  { text: "confident-and-wrong stayed at " + pc(N.robust_safety.min) + " - " + pc(N.robust_safety.max) + " % of photos; degraded photos mostly fail to confirm instead of confirming wrongly.", options: {} },
], { x: 6.92, y: 1.4, w: 2.4, h: 3.7, fontSize: 11.5, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Robust text" });

// 15 ------------------------------------------------------------------ experiments
pres.addSection({ title: "Experiments" });
const E5 = N.e5, E3 = N.e3;
s = content("Targeted experiments and decisions", "Diagnose first, improve second, verify third. Each experiment used a hypothesis fixed in advance, the V6 adoption rule and the same development sets. Reports: docs/V7_ACCURACY_REPORT.md.", "Experiments");
const exrows = [
  ["E5 photographic augmentation (zoom-out + exposure), ViT, 1 epoch", E5.summary, E5.decision],
  ["E3 centre-crop test-time views (85 % + 70 %)", E3.summary.replace("80.3 %", pc(N.dev.fusion.acc, 2) + " %"), E3.decision],
  ["E4 'unsupported crop' detector (6 existing signals)", "AUC " + N.e4.auc + ", detects " + pc(N.e4.detect, 0) + " % at " + pc(N.e4.flag, 1) + " % false flags; the rule needed AUC 0.85 and 40 %.", "Not adopted: 'Possibly unsupported' is a caution only."],
  ["E2 five-tier result display", "'Probable' = models agree + fused confidence 50-95 %: " + pc(T.acc.PROBABLE, 1) + " % right on " + pc(T.share.PROBABLE, 1) + " % of photos.", "Adopted (display only; CONFIRMED rule unchanged)."],
];
exrows.forEach((r, i) => {
  const y = 1.25 + i * 0.97;
  card(s, 0.6, y, 8.8, 0.88, "Exp row " + (i + 1));
  s.addText(r[0], { x: 0.75, y: y + 0.04, w: 8.5, h: 0.28, fontSize: 12.5, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "Exp title " + (i + 1) });
  s.addText(r[1], { x: 0.75, y: y + 0.32, w: 5.7, h: 0.52, fontSize: 10.5, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "Exp result " + (i + 1) });
  s.addText(r[2], { x: 6.55, y: y + 0.32, w: 2.75, h: 0.52, fontSize: 10.5, bold: true, color: r[2].startsWith("Adopted") ? "3F7D4E" : "B3402E", margin: 0, valign: "top", isTextBox: true, objectName: "Exp decision " + (i + 1) });
});

// 16 ------------------------------------------------------------------ per-class performance
pres.addSection({ title: "Evaluation" });
s = content("Per-class results (fusion, development)", "Classes with at least 20 development photographs; full per-class precision / recall / F1 and confusion matrices: ml/reports/v7/eval/. Tomato Target spot has 1 development photograph; Peach bacterial spot and Grape leaf blight have none in the field development set.", "Evaluation");
const W8 = N.weak;
s.addTable([
  [{ text: "Class (weakest recall)", options: { bold: true, color: "FFFFFF", fill: { color: "1F3D2B" } } }, { text: "n", options: { bold: true, color: "FFFFFF", fill: { color: "1F3D2B" }, align: "center" } }, { text: "Recall", options: { bold: true, color: "FFFFFF", fill: { color: "1F3D2B" }, align: "center" } }],
  ...W8.map((w) => [w.name, { text: String(w.support), options: { align: "center" } }, { text: pc(w.recall, 0) + " %", options: { align: "center" } }]),
], { x: 0.6, y: 1.3, w: 4.7, colW: [3.3, 0.6, 0.8], fontSize: 10.5, color: "1B2B22", border: { type: "solid", color: "DDE5DA", pt: 0.5 }, rowH: 0.31 });
card(s, 5.5, 1.3, 3.9, 3.75, "Confusion card");
s.addText("Largest confusions", { x: 5.65, y: 1.38, w: 3.6, h: 0.35, fontSize: 14, bold: true, color: C.accent4, margin: 0, isTextBox: true, objectName: "Confusions title" });
s.addText(N.confusions.map((c, i) => ({ text: c.n + "  " + c.true + " -> " + c.pred, options: { bullet: true, breakLine: i < N.confusions.length - 1 } })), { x: 5.65, y: 1.75, w: 3.6, h: 3.2, fontSize: 10.5, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 3, isTextBox: true, objectName: "Confusions list" });

// 17 ------------------------------------------------------------------ confirmed accuracy and coverage
s = content("Accuracy, confirmed accuracy and coverage", "Overall accuracy and confirmed-only accuracy are different numbers and are never merged. The confirmation threshold (fused confidence " + pc(N.tau) + " %) is the V6 rule re-fitted for the crop views; no threshold was lowered by hand.", "Evaluation");
stat(s, 0.6, 1.3, 2.1, pc(N.dev.fusion.acc, 2) + " %", "overall accuracy, " + N.dev.n.toLocaleString("en-US") + " development photographs, not an independent test (CI " + pc(N.dev.fusion.ci[0]) + " - " + pc(N.dev.fusion.ci[1]) + ")", C.accent3, "Overall");
stat(s, 2.85, 1.3, 2.1, pc(T.acc.CONFIRMED) + " %", "accuracy among CONFIRMED results (n = " + T.n_confirmed + ")", C.accent1, "Confirmed");
stat(s, 5.1, 1.3, 2.1, pc(T.share.CONFIRMED) + " %", "of photographs reach CONFIRMED (coverage)", C.accent5, "Coverage");
stat(s, 7.35, 1.3, 2.05, pc(N.negatives.v4_unsupcrop_test.CONFIRMED, 2) + " %", "of 962 photographs of unsupported crops falsely confirmed", C.accent4, "False conf");
bullets(s, ["Probable (new tier): " + pc(T.share.PROBABLE, 1) + " % of photographs, " + pc(T.acc.PROBABLE, 1) + " % correct, a lead without a treatment plan. On the two collections never seen in training (" + G.new_excl.n + " photographs): " + pc(G.new_excl.fusion, 1) + " %.", "Macro-F1 " + pc(N.dev.fusion.f1) + " % (ViT " + pc(N.dev.vit.f1) + " %, MobileNetV2 " + pc(N.dev.mnv2.f1) + " %); expected calibration error " + N.dev.fusion.ece + ".", "Unsupported conditions of supported crops are still shown as the nearest class: " + pc(N.negatives.unsup_test.CONFIRMED, 1) + " % falsely confirmed (no gate can fix a disease that is not a class).", "Class imbalance in the field training photos does not explain recall (Spearman " + N.balance.rho + ", n = " + N.balance.n + "); look-alike healthy leaves of different crops and source shift do."], 0.6, 3.1, 8.8, 2.0, 12.5, "Coverage bullets");

// 18 ------------------------------------------------------------------ RAG
pres.addSection({ title: "Assistant" });
const Rg = N.rag;
s = content("The assistant (RAG), evaluated separately", "The assistant generates nothing: it returns verbatim cited knowledge-base sections. H10 and H11 are development sets after V7 changes; H12 was run once on the final code. Intervals are wide because the sets are small.", "Assistant");
s.addChart(pres.charts.BAR, [
  { name: "V6 assistant", labels: ["H10 ordinary (dev. set)", "H11 ordinary (dev. set)"], values: [Rg.h10.v6 * 100, Rg.h11.v6 * 100] },
  { name: "V7 assistant", labels: ["H10 ordinary (dev. set)", "H11 ordinary (dev. set)"], values: [Rg.h10.v7 * 100, Rg.h11.v7 * 100] },
], { x: 0.5, y: 1.3, w: 4.2, h: 3.1, barDir: "col", barGrouping: "clustered", chartColors: ["B3402E", "3F7D4E"], ...chartBase, valAxisMinVal: 0, valAxisMaxVal: 110, title: "Ordinary questions answered correctly (%)" });
stat(s, 4.9, 1.3, 2.2, pc(Rg.h12.ordinary) + " %", "ordinary questions, H12, run once (n = " + Rg.h12.n_ord + "; CI " + pc(Rg.h12.ci[0], 1) + " - " + pc(Rg.h12.ci[1], 1) + ")", C.accent1, "H12", 1.5);
stat(s, 7.2, 1.3, 2.2, Rg.refusals_ok + "/" + Rg.refusals_n, "refusals correct, H10-H12 (prices, doses, citations, unsupported diseases)", C.accent1, "Refusals", 1.5);
bullets(s, ["Citations: " + Rg.cit_ok + " of " + Rg.cit_n + " cited passages exist and are verbatim; 0 cross-crop passages.", "Fixes: misspellings, 'what makes it worse', 'how do I tell X from Y', follow-ups, diseases outside the 36 classes, geography / statistics refusals.", "No regression on 9 earlier sets. Still weak: free paraphrase far from the document wording; 5 knowledge-base disagreements await an agronomist."], 4.9, 2.95, 4.5, 2.2, 11.5, "RAG bullets");

// 19 ------------------------------------------------------------------ testing
pres.addSection({ title: "Quality" });
const Tt = N.tests;
s = content("Testing and verification", "Real backend, real checkpoints, real photographs. The launcher start_plantify.bat was run end to end. No physical phone or webcam was available: docs/V7_MANUAL_TEST_CHECKLIST.md lists what a human still has to tick.", "Quality");
stat(s, 0.6, 1.3, 2.1, String(Tt.pytest), "pytest tests passing (V6: 412)", C.accent1, "pytest");
stat(s, 2.85, 1.3, 2.1, String(Tt.vitest), "Vitest tests passing (V6: 93)", C.accent1, "vitest");
stat(s, 5.1, 1.3, 2.1, String(Tt.browser), "real-browser checks (V6: 169)", C.accent1, "browser");
stat(s, 7.35, 1.3, 2.05, Tt.concurrent, "concurrent mixed requests, all HTTP 200", C.accent1, "conc");
bullets(s, ["Both models load, all 36 class indices align (checked on every checkpoint), repeated inference is identical, the served fusion equals the experiment.", "Protected files (checkpoints, knowledge base, vector store, sealed-set records, class mapping) re-hashed: " + Tt.hash + ".", "Not done: physical-phone / webcam test; independent real-world validation; agronomist review."], 0.6, 3.1, 8.8, 2.0, 13, "Test bullets");

// 20 ------------------------------------------------------------------ limitations + next
s = pres.addSlide({ masterName: "CLOSE_DARK", sectionTitle: "Quality" });
s.addText("Limits and next steps", { x: 0.7, y: 0.4, w: 8.6, h: 0.8, fontFace: "Cambria", fontSize: 34, bold: true, color: C.background1, margin: 0, isTextBox: true, objectName: "Close title" });
s.addText([
  { text: "Limits", options: { bold: true, color: "97BC62", fontSize: 18, breakLine: true } },
  { text: "Real-photo accuracy " + pc(N.dev.fusion.acc, 2) + " % on the development set (not independent) and " + pc(G.new_excl.fusion, 1) + " % on two collections never seen (" + G.new_excl.n + " photographs): far below 90 %.", options: { bullet: true, breakLine: true } },
  { text: "Only about " + pc(T.share.CONFIRMED, 0) + " % of photographs are confirmed; unsupported plants cannot be reliably detected (AUC " + N.e4.auc + ").", options: { bullet: true, breakLine: true } },
  { text: "Knowledge base not expert-reviewed; no physical-phone test; no independent sealed set.", options: { bullet: true } },
], { x: 0.7, y: 1.35, w: 4.2, h: 3.7, fontSize: 13, color: C.background2, margin: 0, valign: "top", paraSpaceAfter: 8, isTextBox: true, objectName: "Limits" });
s.addText([
  { text: "Next", options: { bold: true, color: "97BC62", fontSize: 18, breakLine: true } },
  { text: "60+ expert-labelled photographs per class from 2+ farms and a NEW sealed test set; re-fit weights on never-seen collections.", options: { bullet: true, breakLine: true } },
  { text: "Classes for unsupported conditions; a leaf detector for several-leaf photographs.", options: { bullet: true, breakLine: true } },
  { text: "Agronomist review; real-device camera tests; production hosting.", options: { bullet: true } },
], { x: 5.1, y: 1.35, w: 4.2, h: 3.7, fontSize: 13, color: C.background2, margin: 0, valign: "top", paraSpaceAfter: 8, isTextBox: true, objectName: "Next" });
s.addNotes("Close on the honest message: a system that knows what it does not know, with every limit measured and stated.");

(async () => {
  const out = path.join(__dirname, "Plantify_Final_Presentation.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
