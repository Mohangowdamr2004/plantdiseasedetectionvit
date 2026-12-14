// Real-browser QA for the image-aware, evidence-checked analysis: headless Edge/Chrome over the DevTools protocol (Node 22, no extra packages).
// Real backend, real checkpoints (ViT-B/16 + MobileNetV2 main workflow), real CLIP + Qdrant reference index, real photographs. Nothing is mocked.
//
// Run (backend on :5000 and `npm run dev` on :5173 must be running):
//   node qa/browser_qa_analysis_v3.mjs <out-dir> <repo-root> <qa_images.json>   (backend default profile v3)
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const [OUT, ROOT, QAJSON] = process.argv.slice(2);
const BASE = "http://localhost:5173";
const EDGE = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const results = [], consoleErrors = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const rec = (name, ok, detail = "") => { results.push({ name, ok: !!ok, detail: String(detail).slice(0, 300) }); console.log((ok ? "PASS " : "FAIL ") + name + (detail ? "  -- " + String(detail).slice(0, 220) : "")); };
fs.mkdirSync(OUT, { recursive: true });
const P = (p) => path.join(ROOT, p);

const Q = JSON.parse(fs.readFileSync(QAJSON, "utf-8"));
const IMG = { confirmedDisease: Q.confirmed_disease.path, confirmedHealthy: Q.confirmed_healthy.path, lowConf: Q.uncertain_low_confidence.path, vetoCrop: Q.gate_veto_crop?.path, vetoSim: Q.gate_veto_similarity?.path,
  nonPlant: P("ml/field/data/digigreen/00692.jpg") };
for (const [k, v] of Object.entries(IMG)) if (!v || !fs.existsSync(v)) { console.log("FAIL missing input " + k + " " + v); process.exit(2); }

for (const [k, v] of Object.entries(IMG)) if (!fs.existsSync(v)) { console.log("FAIL missing input " + k + " " + v); process.exit(2); }

const proc = spawn(EDGE, ["--headless=new", "--remote-debugging-port=9355", "--disable-gpu", "--no-first-run", `--user-data-dir=${path.join(OUT, "profile")}`, "about:blank"], { stdio: "ignore" });
let tab;
for (let i = 0; i < 120; i++) { try { tab = await (await fetch("http://127.0.0.1:9355/json/new?about:blank", { method: "PUT" })).json(); break; } catch { await sleep(500); } }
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
const go = async (p) => { await send("Page.navigate", { url: BASE + p }); await sleep(600); await waitFor("document.readyState==='complete'"); };
const text = () => ev("document.body.innerText");
const click = (sel) => ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)});if(!e)return false;e.click();return true})()`);
const shot = async (name) => { const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true }); fs.writeFileSync(path.join(OUT, name + ".png"), Buffer.from(r.result.data, "base64")); };
async function chooseFile(file) { const doc = await send("DOM.getDocument", {}); const q = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "input[type=file]" }); await send("DOM.setFileInputFiles", { files: [file], nodeId: q.result.nodeId }); }
const historyTotal = () => ev("fetch('/api/history?limit=200',{headers:{'X-Client-Id':localStorage.getItem('plantify:clientId')}}).then(r=>r.json()).then(j=>j.data.total)");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });

async function analyse(file, { explain = false } = {}) {
  await go("/detect");
  await waitFor("!!document.querySelector('input[name=mode][value=evidence]')", 15000);
  await click("input[name=mode][value=evidence]");
  await chooseFile(file);
  await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 8000);
  const advice = await waitFor("!!document.querySelector('[data-testid=quality-advice]')", 20000);     // V6: pre-flight photo check from /api/image/quality
  const hm = await ev("document.querySelector('.check input[type=checkbox]')?.checked");
  if (!!hm !== explain) await click(".check input[type=checkbox]");
  await click("button[type=submit]");
  const arrived = await waitFor("location.pathname==='/analysis' || !!document.querySelector('.banner--error')", 240000);
  await sleep(800);
  return { advice, arrived, on: (await ev("location.pathname")) === "/analysis", text: await text(), h1: await ev("document.querySelector('h1')?.innerText"),
    status: await ev("document.querySelector('[data-status]')?.getAttribute('data-status')"), state: await ev("document.querySelector('[data-state]')?.getAttribute('data-state')") };
}

// ---------------------------------------------------------------------------------------------------------------- navigation / mode selector
await go("/");
const nav = await ev("[...document.querySelectorAll('nav a')].map(a=>a.innerText.trim()).join('|')");
rec("existing navigation preserved", nav === "Home|Detect|Camera|Models|Assistant|History|About", nav);
await go("/capture");
rec("camera page also offers the evidence-checked analysis mode", await waitFor("!!document.querySelector('input[name=mode][value=evidence]')", 15000));
await go("/detect");
rec("single-model mode is the default and unchanged", await waitFor("!!document.querySelector('input[name=mode][value=single]:checked') && document.querySelectorAll('input[name=model]').length===2", 15000));

// ---------------------------------------------------------------------------------------------------------------- CONFIRMED disease (v3, real field photograph)
const h0 = await (async () => { await go("/"); return historyTotal(); })();
let o = await analyse(IMG.confirmedDisease, { explain: true });
rec("v3 confirmed disease: lands on /analysis with the disease named", o.on && o.status === "CONFIRMED" && /Leaf scorch/i.test(o.h1), `status=${o.status} h1=${o.h1}; offline choice said ${Q.confirmed_disease.label}`);
rec("v3 confirmed: crop and prediction confidence shown, confidence not called accuracy", /Crop:\s*Strawberry/.test(o.text) && /Prediction confidence:\s*\d/.test(o.text) && /not accuracy, not severity/.test(o.text));
rec("v3 confirmed: comparison lists the two main models (ViT-B/16 primary, MobileNetV2 secondary), no Custom CNN, with checkpoint hashes",
  (await ev("document.querySelectorAll('[data-testid=model-comparison] tbody tr').length")) === 2 && /ViT-B\/16/.test(o.text) && /MobileNetV2/.test(o.text) && !/Custom CNN/.test(o.text) && (await ev("[...document.querySelectorAll('[data-testid=model-comparison] code')].every(c=>/^[0-9a-f]{10}…[0-9a-f]{6}$/.test(c.innerText))")));
rec("v3 confirmed: cited knowledge-base passages with source file and section", (await ev("document.querySelectorAll('blockquote.evidence').length")) >= 3 && /Source: legacy_flask_app\/knowledge_base\/strawberry\/leaf_scorch\.md/.test(o.text));
rec("v3 confirmed: symptoms, treatment, prevention present", /Symptoms/.test(o.text) && /Treatment/.test(o.text) && /Prevention/.test(o.text));
rec("v3 confirmed: heatmap shown when requested", await ev("!!document.querySelector('.xai')"));
rec("V6: the chosen photo is checked BEFORE analysing and the advice panel is shown", o.advice);
rec("V6 confirmed: one explanation per main model (ViT attention rollout and MobileNetV2 Grad-CAM) with their limits", (await ev("document.querySelectorAll('.xai').length")) === 2 && /Attention rollout/i.test(o.text) && /Grad-CAM/i.test(o.text) && /What this map can and cannot tell you/.test(o.text) && (await ev("/not proof/i.test(document.body.textContent)")));
rec("V6 confirmed: the fusion summary states the decision rule, the fused confidence and that the evidence is development data", await ev("(()=>{const e=document.querySelector('[data-testid=fusion-summary]');return !!e && /fused confidence/i.test(e.innerText) && /not an independent test/.test(e.innerText) && /(Both models predict the same class|The two models predict different classes)/.test(e.innerText)})()"));
rec("v3 confirmed: accuracy notions kept apart and development vs locked results separated", /Model evaluation accuracy/.test(o.text) && /Prediction confidence/.test(o.text) && /development/i.test(o.text) && /locked/i.test(o.text));
rec("v3 confirmed: no claim of reference-photograph verification (index disabled for v3)", !/Verified by evidence/.test(o.text));
rec("v3 confirmed result is saved to history", (await historyTotal()) === h0 + 1, `history ${h0} -> ${await historyTotal()}`);
await shot("v3_confirmed_desktop");

// ---------------------------------------------------------------------------------------------------------------- CONFIRMED healthy
o = await analyse(IMG.confirmedHealthy);
rec("v3 confirmed healthy: status CONFIRMED and presented as healthy", o.on && o.status === "CONFIRMED" && /healthy/i.test(o.h1 + " " + o.text.slice(0, 600)), `status=${o.status} h1=${o.h1}; offline ${Q.confirmed_healthy.label}`);

// ---------------------------------------------------------------------------------------------------------------- mobile layout
await send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
await sleep(500);
const offenders = await ev("[...document.querySelectorAll('body *')].filter(e=>!e.closest('.table-wrap')&&e.getBoundingClientRect().right>392&&e.getBoundingClientRect().width>0).slice(0,6).map(e=>e.tagName+'.'+String(e.className).slice(0,40)+' '+Math.round(e.getBoundingClientRect().right)).join(' ; ')");
rec("mobile 390px: analysis page has no horizontal page scroll", await ev("document.documentElement.scrollWidth <= window.innerWidth + 1") && !offenders, offenders || "");
await shot("v3_confirmed_mobile");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });

// ---------------------------------------------------------------------------------------------------------------- UNCERTAIN: low calibrated confidence
const checkUncertain = async (label, file, expectText) => {
  const r = await analyse(file);
  rec(`${label}: 'Not confirmed', no diagnosis, no disease heading`, r.on && r.status === "UNCERTAIN" && r.h1 === "Not confirmed" && /No diagnosis is given/.test(r.text), `status=${r.status} h1=${r.h1}`);
  rec(`${label}: the reason is explained to the user`, expectText.test(r.text), (r.text.match(/Why[\s\S]{0,260}/) || [""])[0].replace(/\n/g, " "));
  rec(`${label}: no treatment / prevention text, no confidence line, safe care without a product recommendation`, !/^Treatment$/m.test(r.text) && !/^Prevention$/m.test(r.text) && !/Prediction confidence:/.test(r.text) && /Do not choose or apply any chemical product/.test(r.text));
  return r;
};
await checkUncertain("uncertain (low confidence)", IMG.lowConf, /calibrated score for its prediction is low/);
await shot("v3_uncertain_desktop");
// feedback from the UI (pending, never ground truth)
await click("[data-testid=feedback-form] summary");
await sleep(300);
await ev(`(()=>{const s=document.querySelector('[data-testid=feedback-form] select');const set=Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set;set.call(s,'Tomato___Early_blight');s.dispatchEvent(new Event('change',{bubbles:true}));return true})()`);
rec("feedback form offers the 36 classes", await ev("[...document.querySelectorAll('[data-testid=feedback-form] option')].length > 30"));
await click("[data-testid=feedback-form] button[type=submit]");
rec("feedback submission stored as PENDING with the 'does not change any model' wording", await waitFor("/Report received/.test(document.body.innerText)", 15000) && /not ground truth/.test(await text()));

// ---------------------------------------------------------------------------------------------------------------- the two safety gates (real photographs the confidence rule alone would CONFIRM)
await checkUncertain(`gate veto (crop): bean leaf predicted as '${Q.gate_veto_crop?.predicted}' at ${Q.gate_veto_crop && Q.gate_veto_crop.confidence.toFixed(2)}`, IMG.vetoCrop, /does not recognise the crop the model predicted/);
await checkUncertain(`gate veto (similarity): '${Q.gate_veto_similarity?.predicted}' at ${Q.gate_veto_similarity && Q.gate_veto_similarity.confidence.toFixed(2)}`, IMG.vetoSim, /unlike the training photographs of the predicted condition/);
await shot("v3_gate_veto_desktop");

// ---------------------------------------------------------------------------------------------------------------- REJECTED (non-plant)
o = await analyse(IMG.nonPlant);
rec("rejected (non-plant): no-diagnosis page", o.on && o.state === "NON_PLANT_IMAGE" && /No diagnosis is given/.test(o.text), `state=${o.state}`);
rec("rejected (non-plant): no model table, evidence, confidence or treatment", !(await ev("!!document.querySelector('[data-testid=model-comparison],[data-testid=verification-panel]')")) && !/Prediction confidence:|Treatment/.test(o.text));

// ---------------------------------------------------------------------------------------------------------------- single-model mode, real model (ViT v3) from the browser
await go("/detect");
await waitFor("!!document.querySelector('input[name=model][value=vit_rw_v3]')", 15000);
await click("input[name=model][value=vit_rw_v3]");
await chooseFile(IMG.confirmedDisease);
await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 8000);
await click("button[type=submit]");
const done = await waitFor("/Strawberry|Uncertain prediction|No diagnosis/i.test(document.body.innerText) && !/Analysing|Analyzing/.test(document.body.innerText)", 120000);
const st = await text();
rec("single-model ViT v3 from the browser returns a real, labelled result", done && /Strawberry|Uncertain prediction|Not confirmed/i.test(st), st.slice(0, 160).replace(/\n/g, " "));
await shot("v3_single_model_desktop");

// ---------------------------------------------------------------------------------------------------------------- Models page
await go("/compare");
rec("Models page shows the external field evaluation, target stated honestly", await waitFor("!!document.querySelector('[data-testid=external-evaluation]')", 20000) && /NOT reached|target reached/.test(await text()));
const ext = await text();
rec("Models page separates selective accuracy from overall accuracy and reports false acceptance / rejection", /selective accuracy, not overall/.test(ext) && /False rejection rate/.test(ext) && /False acceptance/.test(ext));
await shot("v3_models_desktop");

rec("no console errors or exceptions", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
const pass = results.filter((r) => r.ok).length;
console.log(`\n${pass}/${results.length} checks passed`);
fs.writeFileSync(path.join(OUT, "results.json"), JSON.stringify({ pass, total: results.length, results }, null, 2));
ws.close(); proc.kill();
process.exit(pass === results.length ? 0 : 1);
