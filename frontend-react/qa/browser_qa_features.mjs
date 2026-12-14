// Real-browser QA for the reviewer features (camera capture, healthy-vs-diseased comparison, heat-map, structured guidance,
// confidence wording). Headless Edge/Chrome over the DevTools protocol, Node 22, no extra packages. Nothing is mocked:
// the camera is Chromium's built-in FAKE DEVICE fed with a real leaf photograph (--use-file-for-fake-video-capture), so
// getUserMedia, the <video> preview, canvas capture, upload and the real Flask models all run for real.
//
// Usage (backend on :5000 and `npm run dev` on :5173 must be running):
//   node qa/browser_qa_features.mjs <output-dir> <diseased-leaf.jpg> <healthy-apple-leaf.jpg> <orange-leaf.jpg>
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const [OUT, DISEASED, HEALTHY_APPLE, ORANGE] = process.argv.slice(2);
const BASE = "http://localhost:5173";
const EDGE = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const results = [], consoleErrors = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const rec = (name, ok, detail = "") => { results.push({ name, ok: !!ok, detail: String(detail).slice(0, 300) }); console.log((ok ? "PASS " : "FAIL ") + name + (detail ? "  -- " + String(detail).slice(0, 200) : "")); };
fs.mkdirSync(OUT, { recursive: true });
// a file of repeated JPEG frames is accepted by Chromium as an MJPEG fake-camera source
const mjpeg = path.join(OUT, "healthy_apple.mjpeg");
fs.writeFileSync(mjpeg, Buffer.concat(Array.from({ length: 30 }, () => fs.readFileSync(HEALTHY_APPLE))));

async function launch(port, extraArgs, initScript, tag) {
  const proc = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${port}`, "--disable-gpu", "--no-first-run",
    `--user-data-dir=${path.join(OUT, "profile_" + tag)}`, ...extraArgs, "about:blank"], { stdio: "ignore" });
  let tab;
  for (let i = 0; i < 120; i++) { try { tab = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json(); break; } catch { await sleep(500); } }
  if (!tab) throw new Error("could not start browser " + tag);
  const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
  let id = 0; const pending = new Map();
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); return; }
    if (d.method === "Runtime.exceptionThrown") consoleErrors.push(`[${tag}] exception: ` + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text));
    if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") consoleErrors.push(`[${tag}] console.error: ` + d.params.args.map((a) => a.value || a.description).join(" ").slice(0, 200));
  };
  const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  for (const m of ["Page.enable", "Runtime.enable", "DOM.enable", "Network.enable"]) await send(m);
  if (initScript) await send("Page.addScriptToEvaluateOnNewDocument", { source: initScript });
  const b = {
    send, proc, ws,
    ev: async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value,
    async waitFor(expr, ms = 20000) { const t = Date.now(); while (Date.now() - t < ms) { if (await b.ev(expr)) return true; await sleep(250); } return false; },
    // V7: the Detect page now opens on the full evidence-checked analysis; this legacy single-model suite selects the single-model mode explicitly after navigating (no assertion was changed).
async go(p) { await send("Page.navigate", { url: BASE + p }); await sleep(700); await b.waitFor("document.readyState==='complete'"); if (/^\/(detect|capture)$/.test(p)) { await b.waitFor("!!document.querySelector('input[name=mode][value=single]')", 12000); await b.ev("(()=>{const r=document.querySelector('input[name=mode][value=single]'); if(r && !r.checked) r.click(); return true})()"); } },
    text: () => b.ev("document.body.innerText"),
    click: (sel) => b.ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)});if(!e)return false;e.click();return true})()`),
    clickText: (tag, t) => b.ev(`(()=>{const e=[...document.querySelectorAll(${JSON.stringify(tag)})].find(x=>x.innerText.trim()===${JSON.stringify(t)});if(!e)return false;e.click();return true})()`),
    async shot(name) { const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true }); fs.writeFileSync(path.join(OUT, name + ".png"), Buffer.from(r.result.data, "base64")); },
    viewport: (w, h, mobile) => send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile }),
    async chooseFile(file) { const doc = await send("DOM.getDocument", {}); const q = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "input[type=file]" }); await send("DOM.setFileInputFiles", { files: [file], nodeId: q.result.nodeId }); },
    close() { try { ws.close(); proc.kill(); } catch { /* ignore */ } },
  };
  await b.viewport(1280, 900, false);
  return b;
}

// records every MediaStreamTrack handed out by getUserMedia so the test can see when the camera is really released
const TRACK_RECORDER = `(() => { window.__tracks = []; const md = navigator.mediaDevices; if (!md || !md.getUserMedia) return;
  const orig = md.getUserMedia.bind(md); md.getUserMedia = async (c) => { const s = await orig(c); s.getTracks().forEach((t) => window.__tracks.push(t)); return s; }; })();`;
const NO_CAMERA_API = `Object.defineProperty(navigator, 'mediaDevices', { value: undefined, configurable: true });`;
const live = "window.__tracks.filter(t=>t.readyState==='live').length";

// =============================== Browser 1: camera granted (fake device showing the healthy apple photo) ===============================
let b = await launch(9341, ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", `--use-file-for-fake-video-capture=${mjpeg}`], TRACK_RECORDER, "cam");
await b.go("/capture");
rec("camera: capture page shows the camera tab and a Start camera button", (await b.waitFor("[...document.querySelectorAll('button')].some(x=>x.innerText==='Start camera')", 8000)) && /Capture a leaf photo/.test(await b.text()));
rec("camera: image upload remains available as an alternative tab", await b.ev("[...document.querySelectorAll('[role=tab]')].some(x=>x.innerText==='Upload a photo')"));
await b.clickText("button", "Start camera");
rec("camera: permission granted -> live preview element is playing frames", await b.waitFor("(()=>{const v=document.querySelector('video');return !!v && v.videoWidth>0 && v.readyState>=2})()", 15000),
  "video " + await b.ev("(()=>{const v=document.querySelector('video');return v?v.videoWidth+'x'+v.videoHeight:'none'})()"));
rec("camera: a live MediaStreamTrack is active while previewing", (await b.ev(live)) >= 1);
await b.shot("camera_live_desktop");
await b.clickText("button", "Capture photo");
rec("camera: capture shows the captured frame", await b.waitFor("!!document.querySelector('img[alt=\"Captured leaf photo\"]')", 8000));
rec("camera: the camera stream is released right after capture", (await b.ev(live)) === 0, "live tracks=" + await b.ev(live));
await b.shot("camera_captured_desktop");
await b.clickText("button", "Retake photo");
rec("camera: retake restarts a live preview", (await b.waitFor("(()=>{const v=document.querySelector('video');return !!v && v.videoWidth>0})()", 15000)) && (await b.ev(live)) === 1 && (await b.ev("window.__tracks.length")) === 2);
await b.clickText("button", "Capture photo");
await b.waitFor("!!document.querySelector('img[alt=\"Captured leaf photo\"]')", 8000);
await b.click("input[name=show-preserved]"); await b.waitFor("!!document.querySelector('input[name=model][value=vit]')", 10000);
await b.click("input[name=model][value=vit]");
await b.waitFor("!document.querySelector('button[type=submit]').disabled", 8000);
await b.click("button[type=submit]");
const gotCam = await b.waitFor("location.pathname==='/results' && !!document.querySelector('h1')", 120000);
await sleep(1000);
let t = await b.text();
const h1 = await b.ev("document.querySelector('h1')?.innerText");
rec("camera -> API: the captured photo gets a real prediction on /results", gotCam, "h1=" + h1);
rec("camera -> API: the fake camera showed a HEALTHY apple leaf and the ViT says healthy apple", /Healthy/.test(await b.ev("document.querySelector('.results__head .badge')?.innerText") || "") && /Healthy/i.test(h1), "h1=" + h1);

// ---- results page content for this (healthy) prediction ----
const conf = await b.ev("document.querySelector('.confblock__label')?.innerText");
rec("confidence: shown as 'Prediction confidence: XX.X%'", /^Prediction confidence: \d{1,3}\.\d%$/.test(conf || ""), conf);
rec("confidence: required explanation sentence is displayed verbatim", t.includes("Prediction confidence represents the model's score for its predicted class. It does not indicate the percentage of the leaf or plant affected by disease."));
// the confidence block itself must not talk about severity / infection; elsewhere on the page the words appear only to say that confidence and the
// out-of-distribution check are NOT severity (image-validation limitations text)
const confBlock = await b.ev("document.querySelector('.confblock')?.innerText") || "";
rec("confidence: never presented as severity / infection percentage / calibrated probability", !/severity|infection percentage|% infected/i.test(confBlock) && /not a calibrated probability/.test(confBlock));
rec("comparison: healthy prediction labelled healthy, with side-by-side figures", /Predicted: healthy/.test(t) && /Your uploaded photo/.test(t) && /Reference example — not your photo/.test(t));
rec("comparison: healthy Apple reference image actually loads (decoded)", await b.waitFor("(()=>{const i=document.querySelector('img[alt^=\"Healthy Apple reference\"]');return !!i&&i.complete&&i.naturalWidth>0})()", 8000));
rec("comparison: the user's photo (camera capture) is shown beside it", await b.ev("(()=>{const i=document.querySelector('img[alt=\"Your uploaded leaf\"]');return !!i&&i.complete&&i.naturalWidth>0})()"));
await b.shot("results_healthy_camera_desktop");
rec("heatmap: ViT attention rollout panel, original and overlay decoded at identical size", await b.ev(`(()=>{const o=document.querySelector('img[alt="Original leaf photo"]'),h=document.querySelector('img[alt^="Heatmap overlay"]');
  return !!o&&!!h&&o.naturalWidth>0&&o.naturalWidth===h.naturalWidth&&o.naturalHeight===h.naturalHeight&&o.naturalWidth+'x'+o.naturalHeight===o.getAttribute('width')+'x'+o.getAttribute('height')})()`));
rec("heatmap: method + limitation text (not confirmed infected pixels, ViT-only method)", /Attention rollout \(ViT\)/.test(t) && /not confirmed infected pixels/.test(t) && /available only for the ViT/.test(t) && /no infected-area percentage/.test(t));
await b.ev("(()=>{const r=document.querySelector('input[aria-label=\"Heatmap opacity\"]');const s=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;s.call(r,'10');r.dispatchEvent(new Event('input',{bubbles:true}));})()");
await sleep(300);
rec("heatmap: opacity slider changes the overlay transparency", Math.abs(parseFloat(await b.ev("document.querySelector('img.xai__heat').style.opacity")) - 0.1) < 0.001 && /Heatmap opacity: 10%/.test(await b.text()));
await b.shot("results_heatmap_desktop");
t = await b.text();
for (const title of ["Symptoms", "Possible causes", "Treatment options", "Prevention methods", "Agricultural management guidance", "Recovery monitoring", "Source references", "General guidance"]) {
  rec(`guidance: section '${title}' present`, new RegExp(title).test(t));
}
rec("guidance: fields say where their text came from; general guidance is separate", /From the knowledge base \(verbatim\)/.test(t) && /general — not from the disease document/.test(t) && /Source: legacy_flask_app\/knowledge_base\/apple\/healthy\.md/.test(t));
rec("guidance: recovery monitoring is honest that there is no recovery timeline in the knowledge base", /no recovery timeline/.test(t));
rec("guidance: no dosage-style numbers anywhere on the page", !/\b\d+(\.\d+)?\s*(ml|g|kg|oz|lbs?|gal|gallons?|litres?|liters?|ppm|tbsp|tsp)\b|per (acre|hectare|gallon|litre|liter)/i.test(t));

// leaving the page while the camera is live must release it
await b.go("/capture");
await b.clickText("button", "Start camera");
await b.waitFor("(()=>{const v=document.querySelector('video');return !!v && v.videoWidth>0})()", 15000);
const liveBefore = await b.ev(live);
await b.ev("(()=>{const a=[...document.querySelectorAll('nav a')].find(x=>x.getAttribute('href')==='/about');a.click()})()");
await sleep(800);
rec("camera: leaving the capture page (client-side navigation) stops the live stream", liveBefore >= 1 && (await b.ev(live)) === 0 && (await b.ev("location.pathname")) === "/about", `live before=${liveBefore}, after=${await b.ev(live)}`);
// switching to the upload tab while live also releases it
await b.go("/capture");
await b.clickText("button", "Start camera");
await b.waitFor("(()=>{const v=document.querySelector('video');return !!v && v.videoWidth>0})()", 15000);
await b.clickText("[role=tab]", "Upload a photo");
await sleep(600);
rec("camera: switching to the upload tab stops the live stream", (await b.ev(live)) === 0);
await b.go("/capture"); // fresh page: no tracks started yet
await b.clickText("button", "Start camera");
await b.waitFor("(()=>{const v=document.querySelector('video');return !!v && v.videoWidth>0})()", 15000);
await b.send("Page.navigate", { url: BASE + "/about" }); await sleep(1200); // hard navigation (pagehide)
b.close();

// =============================== Browser 2: camera permission DENIED ===============================
b = await launch(9342, ["--use-fake-device-for-media-stream"], TRACK_RECORDER, "denied");
await b.send("Browser.setPermission", { permission: { name: "videoCapture" }, setting: "denied", origin: BASE });
await b.go("/capture");
await b.clickText("button", "Start camera");
rec("camera: permission denied -> clear message, no crash", await b.waitFor("/Camera permission was denied/.test(document.body.innerText)", 10000), (await b.text()).match(/Camera permission was denied[^\n]*/)?.[0]);
rec("camera: denied -> 'Upload a photo instead' and 'Try again' offered", await b.ev("['Upload a photo instead','Try again'].every(l=>[...document.querySelectorAll('button')].some(x=>x.innerText===l))"));
await b.shot("camera_denied_desktop");
await b.clickText("button", "Upload a photo instead");
rec("camera: the upload alternative works after a denial", await b.waitFor("!!document.querySelector('input[type=file]') && location.pathname==='/detect'", 5000));
await b.chooseFile(DISEASED);
rec("upload: image preview shown after choosing a file", await b.waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 5000));
b.close();

// =============================== Browser 3: device without camera API ===============================
b = await launch(9343, [], NO_CAMERA_API, "nocam");
await b.go("/capture");
rec("camera: unsupported device -> message, no Start button", await b.waitFor("/does not support camera access/.test(document.body.innerText)", 8000) && !(await b.ev("[...document.querySelectorAll('button')].some(x=>x.innerText==='Start camera')")));
await b.shot("camera_unsupported_desktop");
b.close();

// =============================== Browser 4: all models on a diseased leaf (upload), Orange without healthy class, layout ===============================
b = await launch(9344, [], null, "models");
const methodFor = { vit: "Attention rollout (ViT)", mobilenetv2: "Grad-CAM (convolutional network)", cnn: "Grad-CAM (convolutional network)", vit_legacy: "Attention rollout (ViT)" };
for (const key of ["vit", "mobilenetv2", "cnn", "vit_legacy"]) {
  await b.go("/detect");
  await b.waitFor("!!document.querySelector('input[name=show-preserved]')", 10000);
  await b.click("input[name=show-preserved]");   // two-model main workflow: the preserved checkpoints are behind a toggle
  await b.waitFor("document.querySelectorAll('input[name=model]').length>=4", 10000);
  await b.chooseFile(DISEASED);
  await b.waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 5000);
  await b.click(`input[name=model][value=${key}]`);
  rec(`explain[${key}]: Detect page names the method for this model`, key.startsWith("vit") ? /attention rollout, available only for the ViT/.test(await b.text()) : /Grad-CAM for this convolutional model/.test(await b.text()));
  await b.click("button[type=submit]");
  await b.waitFor("location.pathname==='/results' && !!document.querySelector('h1')", 120000);
  await b.waitFor("!!document.querySelector('img[alt^=\"Heatmap overlay\"]')", 20000);
  await sleep(500);
  t = await b.text();
  const dims = await b.ev(`(()=>{const o=document.querySelector('img[alt="Original leaf photo"]'),h=document.querySelector('img[alt^="Heatmap overlay"]');return o&&h?[o.naturalWidth,o.naturalHeight,h.naturalWidth,h.naturalHeight].join(','):'missing'})()`);
  const [ow, oh, hw, hh] = dims.split(",").map(Number);
  rec(`explain[${key}]: real heatmap shown with the right method label`, t.includes(methodFor[key]) && ow > 0 && ow === hw && oh === hh, `${methodFor[key]} ${dims}`);
  rec(`explain[${key}]: limitation wording present, no infected-area claim`, /not confirmed infected pixels/.test(t) && /lesion segmentation/.test(t) && !/\d+(\.\d+)?\s*%\s*(of the leaf )?(is |are )?(infected|affected|diseased)/i.test(t));
  rec(`comparison[${key}]: diseased prediction beside the Apple healthy reference`, /Predicted: diseased/.test(t) && /Cedar apple rust/i.test(t) && /Healthy Apple reference example/.test(await b.ev("[...document.querySelectorAll('img')].map(i=>i.alt).join('|')")));
  if (key === "mobilenetv2") await b.shot("results_gradcam_mobilenet_desktop");
  if (key === "vit") await b.shot("results_diseased_vit_desktop");
}
// Orange: the dataset has no healthy class -> no reference image, clearly stated
await b.go("/detect");
await b.waitFor("!!document.querySelector('input[name=show-preserved]')", 10000);
await b.click("input[name=show-preserved]");   // two-model main workflow: the preserved checkpoints are behind a toggle
await b.waitFor("document.querySelectorAll('input[name=model]').length>=4", 10000);
await b.chooseFile(ORANGE);
await b.waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 5000);
await b.click("input[name=show-preserved]"); await b.waitFor("!!document.querySelector('input[name=model][value=vit]')", 10000);
await b.click("input[name=model][value=vit]");
await b.click("button[type=submit]");
await b.waitFor("location.pathname==='/results' && !!document.querySelector('h1')", 120000);
await sleep(1000);
t = await b.text();
rec("comparison: crop without a healthy class -> 'No reference available' + reason, no reference image", /No reference available/.test(t) && /dataset has no healthy class for this crop/.test(t)
  && !(await b.ev("[...document.querySelectorAll('img')].some(i=>/reference example/i.test(i.alt))")), (await b.ev("document.querySelector('h1')?.innerText")));
await b.shot("results_orange_no_reference_desktop");
// layout of the new result page on small screens
for (const [name, w, hgt] of [["mobile375", 375, 812], ["tablet768", 768, 1024]]) {
  await b.viewport(w, hgt, w < 500);
  for (const route of ["/results", "/capture"]) {
    await b.go(route); await sleep(900);
    const over = await b.ev("document.documentElement.scrollWidth - window.innerWidth");
    rec(`responsive ${name}: ${route} has no horizontal page scroll`, over <= 1, `overflow=${over}px`);
    if (route === "/results") await b.shot(`results_${name}`);
  }
}
b.close();

rec("console: no uncaught exceptions or console.error during the run", consoleErrors.length === 0, consoleErrors.slice(0, 4).join(" || "));
fs.writeFileSync(path.join(OUT, "qa_features_results.json"), JSON.stringify({ results, consoleErrors }, null, 2));
console.log(`\n${results.filter((r) => r.ok).length}/${results.length} browser checks passed`);
process.exit(0);
