// Real-browser QA for image validation / OOD handling: headless Edge/Chrome over the DevTools protocol (Node 22, no extra packages).
// Real backend, real checkpoints, real CLIP plant-presence model, real unrelated photographs. Nothing is mocked.
//
// Prepare inputs once (deterministic, no model outcome is consulted):  python -m ml.ood.prepare_qa_inputs <dir> 5
// Run (backend on :5000 and `npm run dev` on :5173 must be running):    node qa/browser_qa_validation.mjs <out-dir> <dir>/qa_inputs.json
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const [OUT, INPUTS] = process.argv.slice(2);
const inputs = JSON.parse(fs.readFileSync(INPUTS, "utf-8"));
const BASE = "http://localhost:5173";
const EDGE = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const MODEL = process.env.QA_MODEL || "mobilenetv2";
const results = [], consoleErrors = [], outcomes = {};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const rec = (name, ok, detail = "") => { results.push({ name, ok: !!ok, detail: String(detail).slice(0, 300) }); console.log((ok ? "PASS " : "FAIL ") + name + (detail ? "  -- " + String(detail).slice(0, 220) : "")); };
fs.mkdirSync(OUT, { recursive: true });

const proc = spawn(EDGE, ["--headless=new", "--remote-debugging-port=9351", "--disable-gpu", "--no-first-run", `--user-data-dir=${path.join(OUT, "profile")}`, "about:blank"], { stdio: "ignore" });
let tab;
for (let i = 0; i < 120; i++) { try { tab = await (await fetch("http://127.0.0.1:9351/json/new?about:blank", { method: "PUT" })).json(); break; } catch { await sleep(500); } }
if (!tab) { console.log("FAIL could not start browser"); process.exit(2); }
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map();
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); return; }
  if (d.method === "Runtime.exceptionThrown") consoleErrors.push("exception: " + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text));
  if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") consoleErrors.push("console.error: " + d.params.args.map((a) => a.value || a.description).join(" ").slice(0, 200));
};
const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
for (const m of ["Page.enable", "Runtime.enable", "DOM.enable", "Network.enable"]) await send(m);
const ev = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
const waitFor = async (expr, ms = 20000) => { const t = Date.now(); while (Date.now() - t < ms) { if (await ev(expr)) return true; await sleep(250); } return false; };
// V7: the Detect page now opens on the full evidence-checked analysis; this legacy single-model suite selects the single-model mode explicitly after navigating (no assertion was changed).
const go = async (p) => { await send("Page.navigate", { url: BASE + p }); await sleep(600); await waitFor("document.readyState==='complete'"); if (/^\/(detect|capture)$/.test(p)) { await waitFor("!!document.querySelector('input[name=mode][value=single]')", 12000); await ev("(()=>{const r=document.querySelector('input[name=mode][value=single]'); if(r && !r.checked) r.click(); return true})()"); } };
const text = () => ev("document.body.innerText");
const click = (sel) => ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)});if(!e)return false;e.click();return true})()`);
const shot = async (name) => { const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true }); fs.writeFileSync(path.join(OUT, name + ".png"), Buffer.from(r.result.data, "base64")); };
async function chooseFile(file) { const doc = await send("DOM.getDocument", {}); const q = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "input[type=file]" }); await send("DOM.setFileInputFiles", { files: [file], nodeId: q.result.nodeId }); }
const historyTotal = () => ev("fetch('/api/history?limit=200',{headers:{'X-Client-Id':localStorage.getItem('plantify:clientId')}}).then(r=>r.json()).then(j=>j.data.total)");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });

// upload one image through the real Detect page; returns what the UI shows
async function analyse(file, model = MODEL) {
  await go("/detect");
  await waitFor("!!document.querySelector('input[name=show-preserved]')", 10000);
  await click("input[name=show-preserved]");   // two-model main workflow: the preserved checkpoints are behind a toggle
  await waitFor("document.querySelectorAll('input[name=model]').length>=4", 10000);
  await chooseFile(file);
  await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 8000);
  await click(`input[name=model][value=${model}]`);
  await click("button[type=submit]");
  const arrived = await waitFor("location.pathname==='/results' || !!document.querySelector('.banner--error')", 180000);
  await sleep(600);
  const onResults = (await ev("location.pathname")) === "/results";
  return {
    arrived, onResults, state: await ev("document.querySelector('[data-state]')?.getAttribute('data-state')"),
    h1: await ev("document.querySelector('h1')?.innerText"), text: await text(),
    hasConfidence: await ev("!!document.querySelector('.confblock')"), hasHeatmap: await ev("!!document.querySelector('.xai')"),
    hasComparison: await ev("!!document.querySelector('.cmp')"), hasTreatment: /Treatment options|Possible causes/.test(await text()),
  };
}
const ACCEPTED = ["SUPPORTED_PREDICTION", "HEALTHY_PREDICTION"];
const noDiagnosis = (o) => !o.hasConfidence && !o.hasComparison && !o.hasHeatmap && !o.hasTreatment && !/Prediction confidence:|Disease detected/.test(o.text);

// ---------- supported leaves are accepted and clearly labelled as validated ----------
const before = await (async () => { await go("/"); return historyTotal(); })();
let o = await analyse(inputs.healthy_apple);
rec(`validated healthy leaf [${MODEL}]: state HEALTHY_PREDICTION, 'Image validated', normal result with confidence`, o.state === "HEALTHY_PREDICTION" && /Image validated/.test(o.text) && o.hasConfidence && /Healthy/.test(o.h1), `state=${o.state} h1=${o.h1}`);
await shot("validation_accepted_healthy_desktop");
o = await analyse(inputs.diseased);
rec(`validated diseased leaf [${MODEL}]: state SUPPORTED_PREDICTION with the disease named`, o.state === "SUPPORTED_PREDICTION" && /Cedar apple rust/i.test(o.h1) && /Validated — disease predicted/.test(o.text), `state=${o.state} h1=${o.h1}`);
const afterAccepted = await historyTotal();
rec("accepted predictions are stored in history", afterAccepted === before + 2, `history ${before} -> ${afterAccepted}`);

// ---------- unrelated photographs: no diagnosis ----------
const shotStates = new Set();
let totalN = 0, totalAccepted = 0;
for (const [cat, files] of Object.entries(inputs.categories)) {
  let acc = 0; const states = {};
  for (const f of files) {
    o = await analyse(f);
    totalN++;
    states[o.state || "none"] = (states[o.state || "none"] || 0) + 1;
    if (ACCEPTED.includes(o.state)) { acc++; totalAccepted++; continue; }
    // every non-accepted outcome must look different from a result and carry no diagnosis
    if (!noDiagnosis(o) || !/No diagnosis is given/.test(o.text) || !/clear photograph/.test(o.text)) rec(`rejected page for ${cat} leaks diagnosis content`, false, JSON.stringify({ state: o.state, h1: o.h1 }));
    if (cat !== "humans" && !shotStates.has(o.state)) { shotStates.add(o.state); await shot(`validation_${o.state}_desktop`); }
  }
  outcomes[cat] = states;
  rec(`${cat} (${files.length} unrelated photos, test half): at most 1 accepted as a diagnosis, the rest show no diagnosis`, acc <= 1, JSON.stringify(states));
}
rec("overall false acceptance in this browser sample is reported", true, `${totalAccepted}/${totalN} unrelated photos accepted (${(100 * totalAccepted / Math.max(1, totalN)).toFixed(1)}%)`);
rec("at least three DIFFERENT non-accepted state pages were rendered across the categories", shotStates.size >= 3, [...shotStates].join(", "));

// ---------- quality ----------
o = await analyse(inputs.blurred);
rec("blurred supported leaf -> LOW_QUALITY_IMAGE, no diagnosis, names the blur", o.state === "LOW_QUALITY_IMAGE" && noDiagnosis(o) && /blurred|sharpness/i.test(o.text), `state=${o.state}`);
await shot("validation_blurred_desktop");
o = await analyse(inputs.lowres);
rec("low-resolution supported leaf -> LOW_QUALITY_IMAGE with the pixel numbers", o.state === "LOW_QUALITY_IMAGE" && noDiagnosis(o) && /px/.test(o.text), `state=${o.state}`);

// ---------- unreadable ----------
await go("/detect");
await waitFor("!!document.querySelector('input[name=show-preserved]')", 10000);
await click("input[name=show-preserved]");   // two-model main workflow: the preserved checkpoints are behind a toggle
await waitFor("document.querySelectorAll('input[name=model]').length>=4", 10000);
await chooseFile(inputs.unreadable);
await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 8000);
await click("button[type=submit]");
rec("unreadable file -> 'Image could not be read' (VALIDATION_ERROR), stays on the Detect page", await waitFor("/Image could not be read/.test(document.body.innerText)", 20000) && (await ev("location.pathname")) === "/detect");
await shot("validation_error_desktop");

// ---------- guidance, assistant, history, layout ----------
o = await analyse(inputs.categories.animals[0]);
const ask = await ev("(()=>{const a=[...document.querySelectorAll('a')].find(x=>/photo requirements/.test(x.innerText));if(!a)return false;a.click();return true})()");
await sleep(2500);
t0: {
  const t = await text();
  rec("'Ask the assistant about photo requirements' opens the assistant and it answers from the cited guidance document", ask && /backend\/guidance\/image_capture\.md|Photographing a leaf for Plantify/.test(t) && /Photograph one leaf/.test(t), t.match(/Source[^\n]{0,80}/)?.[0]);
  await shot("validation_assistant_photo_guidance_desktop");
}
const afterRejected = await historyTotal();
rec("rejected / uncertain images are NOT stored in history", afterRejected === afterAccepted, `history stayed ${afterAccepted} -> ${afterRejected}`);
await send("Emulation.setDeviceMetricsOverride", { width: 375, height: 812, deviceScaleFactor: 1, mobile: true });
o = await analyse(inputs.categories.buildings[0]);
const over = await ev("document.documentElement.scrollWidth - window.innerWidth");
rec("rejected-image page has no horizontal scroll at 375 px", over <= 1, `overflow=${over}px state=${o.state}`);
await shot("validation_rejected_mobile375");

rec("console: no uncaught exceptions or console.error during the run", consoleErrors.length === 0, consoleErrors.slice(0, 4).join(" || "));
fs.writeFileSync(path.join(OUT, "qa_validation_results.json"), JSON.stringify({ model: MODEL, results, outcomes, consoleErrors }, null, 2));
console.log(`\n${results.filter((r) => r.ok).length}/${results.length} browser checks passed`);
ws.close(); proc.kill(); process.exit(0);
