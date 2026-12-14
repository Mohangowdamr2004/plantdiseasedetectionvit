// Real-browser QA for the image-aware, evidence-checked analysis: headless Edge/Chrome over the DevTools protocol (Node 22, no extra packages).
// Real backend, real checkpoints (ViT-B/16, MobileNetV2, custom CNN), real CLIP + Qdrant reference index, real photographs. Nothing is mocked.
//
// Run (backend on :5000 and `npm run dev` on :5173 must be running):
//   node qa/browser_qa_analysis.mjs <out-dir> <repo-root>
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const [OUT, ROOT] = process.argv.slice(2);
const BASE = "http://localhost:5173";
const EDGE = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const results = [], consoleErrors = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const rec = (name, ok, detail = "") => { results.push({ name, ok: !!ok, detail: String(detail).slice(0, 300) }); console.log((ok ? "PASS " : "FAIL ") + name + (detail ? "  -- " + String(detail).slice(0, 220) : "")); };
fs.mkdirSync(OUT, { recursive: true });
const P = (p) => path.join(ROOT, p);
const IMG = {
  confirmed: P("MP_dataset/Tomato___Early_blight/aafda29f-64e8-4f9a-8b71-d32b5ee27fef___RS_Erly.B 9431_180deg.JPG"),
  healthy: P("MP_dataset/Apple___healthy/30fb851f-052b-4b63-bc29-6d824a764fd5___RS_HL 5916.JPG"),
  disagree: P("ml/field/data/plantwild/pw_cherry_powdery_mildew_0089.jpg"),
  wrongAllAgree: P("ml/field/data/plantwild/pw_tomato_leaf_mold_0060.jpg"),
  unsupported: P("ml/field/data/plantwild/pw_blueberry_rust_0015.jpg"),
  nonPlant: P("ml/field/data/digigreen/00692.jpg"),
};
for (const [k, v] of Object.entries(IMG)) if (!fs.existsSync(v)) { console.log("FAIL missing input " + k + " " + v); process.exit(2); }

const proc = spawn(EDGE, ["--headless=new", "--remote-debugging-port=9353", "--disable-gpu", "--no-first-run", `--user-data-dir=${path.join(OUT, "profile")}`, "about:blank"], { stdio: "ignore" });
let tab;
for (let i = 0; i < 120; i++) { try { tab = await (await fetch("http://127.0.0.1:9353/json/new?about:blank", { method: "PUT" })).json(); break; } catch { await sleep(500); } }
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
  const hm = await ev("document.querySelector('.check input[type=checkbox]')?.checked");
  if (!!hm !== explain) await click(".check input[type=checkbox]");
  await click("button[type=submit]");
  const arrived = await waitFor("location.pathname==='/analysis' || !!document.querySelector('.banner--error')", 240000);
  await sleep(800);
  return { arrived, on: (await ev("location.pathname")) === "/analysis", text: await text(), h1: await ev("document.querySelector('h1')?.innerText"),
    status: await ev("document.querySelector('[data-status]')?.getAttribute('data-status')"), state: await ev("document.querySelector('[data-state]')?.getAttribute('data-state')") };
}

// ---------------------------------------------------------------------------------------------------------------- navigation / mode selector
await go("/");
const nav = await ev("[...document.querySelectorAll('nav a')].map(a=>a.innerText.trim()).join('|')");
rec("existing navigation preserved", nav === "Home|Detect|Camera|Models|Assistant|History|About", nav);
await go("/capture");
rec("camera page also offers the evidence-checked analysis mode", await waitFor("!!document.querySelector('input[name=mode][value=evidence]')", 15000));
await go("/detect");
rec("single-model mode is the default and unchanged", await waitFor("!!document.querySelector('input[name=mode][value=single]:checked') && document.querySelectorAll('input[name=model]').length>=4", 15000));

// ---------------------------------------------------------------------------------------------------------------- confirmed laboratory photograph
const h0 = await (async () => { await go("/"); return historyTotal(); })();
let o = await analyse(IMG.confirmed, { explain: true });
rec("confirmed: lands on /analysis with the disease named", o.on && o.status === "CONFIRMED" && /Early blight/.test(o.h1), `status=${o.status} h1=${o.h1}`);
rec("confirmed: crop and prediction confidence shown, confidence not called accuracy", /Crop:\s*Tomato/.test(o.text) && /Prediction confidence:\s*\d/.test(o.text) && /not accuracy, not severity/.test(o.text));
rec("confirmed: model comparison lists ViT-B/16, MobileNetV2 and Custom CNN with agreement and checkpoint hashes",
  (await ev("document.querySelectorAll('[data-testid=model-comparison] tbody tr').length")) === 3 && /ViT-B\/16/.test(o.text) && /MobileNetV2/.test(o.text) && /Custom CNN/.test(o.text) && (await ev("[...document.querySelectorAll('[data-testid=model-comparison] code')].every(c=>/^[0-9a-f]{10}…[0-9a-f]{6}$/.test(c.innerText))")));
rec("confirmed: held-out test accuracy labelled as such (not per-image)", /Held-out test accuracy/.test(o.text) && /99\.\d\d%/.test(o.text));
await ev("document.querySelectorAll('.refs img').forEach(i=>{i.loading='eager';i.scrollIntoView()})");
await sleep(2500);
rec("confirmed: RAG verification status 'Verified by evidence' + visual reference thumbnails really loaded",
  /Verified by evidence/.test(o.text) && (await ev("(()=>{const im=[...document.querySelectorAll('.refs img')];return im.length>=3&&im.every(i=>i.complete&&i.naturalWidth>0)})()")),
  await ev("JSON.stringify([...document.querySelectorAll('.refs img')].map(i=>[i.getAttribute('src'),i.complete,i.naturalWidth]))"));
await ev("window.scrollTo(0,0)");
rec("confirmed: cited knowledge-base passages with source file and section", (await ev("document.querySelectorAll('blockquote.evidence').length")) >= 3 && /Source: legacy_flask_app\/knowledge_base\/tomato\/early_blight\.md/.test(o.text));
rec("confirmed: symptoms, treatment, prevention present with sources", /Symptoms/.test(o.text) && /Treatment/.test(o.text) && /Prevention/.test(o.text) && /Source references/.test(o.text));
rec("confirmed: heatmap shown when requested", await ev("!!document.querySelector('.xai')"));
rec("confirmed: three accuracy notions kept apart; external 95% target stated as not reached", /1 · Model evaluation accuracy/.test(o.text) && /2 · Prediction confidence/.test(o.text) && /3 · Evidence verification/.test(o.text) && /target was not reached/.test(o.text));
rec("confirmed: wording never claims RAG changes weights / retrains", !/retrain(ed|s) the model automatically|updates? the weights/i.test(o.text));
await shot("analysis_confirmed_desktop");
rec("confirmed result is saved to history", (await historyTotal()) === h0 + 1, `history ${h0} -> ${await historyTotal()}`);

// ---------------------------------------------------------------------------------------------------------------- mobile layout (no horizontal page scroll)
await send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
await sleep(500);
const offenders = await ev("[...document.querySelectorAll('body *')].filter(e=>!e.closest('.table-wrap')&&e.getBoundingClientRect().right>392&&e.getBoundingClientRect().width>0).slice(0,6).map(e=>e.tagName+'.'+String(e.className).slice(0,40)+' '+Math.round(e.getBoundingClientRect().right)).join(' ; ')");
rec("mobile 390px: confirmed analysis page has no horizontal page scroll", await ev("document.documentElement.scrollWidth <= window.innerWidth + 1") && !offenders, offenders || (await ev("document.documentElement.scrollWidth + ' vs ' + window.innerWidth")));
await shot("analysis_confirmed_mobile");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });

// ---------------------------------------------------------------------------------------------------------------- uncertain: model disagreement
o = await analyse(IMG.disagree);
rec("uncertain (models disagree): 'Not confirmed', no diagnosis, no disease heading", o.on && o.status === "UNCERTAIN" && o.h1 === "Not confirmed" && /No diagnosis is given/.test(o.text), `status=${o.status} h1=${o.h1}`);
rec("uncertain: shows why and which model(s) disagree", /Why/.test(o.text) && /do not agree on the same disease/.test(o.text) && (await ev("document.querySelectorAll('[data-testid=uncertain-panel] ul li').length")) > 2 && /disagrees/.test(o.text));
rec("uncertain: asks for better photographs and gives safe general care without a product recommendation", /What would help/.test(o.text) && /Safe general plant care/.test(o.text) && /Do not choose or apply any chemical product/.test(o.text));
rec("uncertain: no treatment / prevention text for the unconfirmed candidate and no confidence line", !/^Treatment$/m.test(o.text) && !/^Prevention$/m.test(o.text) && !/Prediction confidence:/.test(o.text));
rec("uncertain: measured reliability is a statement, not a confirmation", /not a confirmation/.test(o.text) || /RAG|Evidence verification/.test(o.text));
await shot("analysis_uncertain_desktop");

// feedback from the UI (pending, never ground truth)
await click("[data-testid=feedback-form] summary");
await sleep(300);
await ev(`(()=>{const s=document.querySelector('[data-testid=feedback-form] select');const set=Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set;set.call(s,'Cherry_(including_sour)___Powdery_mildew');s.dispatchEvent(new Event('change',{bubbles:true}));return true})()`);
const optionsOk = await ev("[...document.querySelectorAll('[data-testid=feedback-form] option')].length > 30");
rec("feedback form offers the 36 classes", optionsOk);
// the candidate here IS the powdery-mildew label (correct): choose another label to test the flow end to end
await ev(`(()=>{const s=document.querySelector('[data-testid=feedback-form] select');const set=Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set;set.call(s,'Tomato___Early_blight');s.dispatchEvent(new Event('change',{bubbles:true}));return true})()`);
await click("[data-testid=feedback-form] button[type=submit]");
rec("feedback submission stored as PENDING with the 'does not change any model' wording", await waitFor("/Report received/.test(document.body.innerText)", 15000) && /not ground truth/.test(await text()));
const fb = await ev("fetch('/api/feedback',{headers:{'X-Client-Id':localStorage.getItem('plantify:clientId')}}).then(r=>r.json()).then(j=>JSON.stringify(j.data.items.map(i=>i.status)))");
rec("feedback list shows the submission as pending (never verified by the API)", /^\["pending"(,"pending")*\]$/.test(fb), fb);

// ---------------------------------------------------------------------------------------------------------------- uncertain: every model agrees but the answer is wrong (field photograph)
o = await analyse(IMG.wrongAllAgree);
rec("incorrect unanimous prediction on a real-world photograph is NOT confirmed", o.on && o.status === "UNCERTAIN" && o.h1 === "Not confirmed", `status=${o.status}`);

// ---------------------------------------------------------------------------------------------------------------- rejected
for (const [name, file] of [["unsupported crop", IMG.unsupported], ["non-plant", IMG.nonPlant]]) {
  o = await analyse(file);
  const rejected = o.on && ["UNSUPPORTED_CROP", "OUT_OF_DISTRIBUTION", "NON_PLANT_IMAGE", "LOW_QUALITY_IMAGE"].includes(o.state);
  rec(`rejected (${name}): no-diagnosis page`, rejected && /No diagnosis is given/.test(o.text), `state=${o.state}`);
  rec(`rejected (${name}): no model table, evidence, confidence or treatment`, !(await ev("!!document.querySelector('[data-testid=model-comparison],[data-testid=verification-panel]')")) && !/Prediction confidence:|Verified by evidence|Treatment/.test(o.text));
}
await shot("analysis_rejected_desktop");

// ---------------------------------------------------------------------------------------------------------------- Models page
await go("/compare");
rec("Models page shows the external field evaluation, 95% target stated honestly", await waitFor("!!document.querySelector('[data-testid=external-evaluation]')", 20000) && /NOT reached|95% target reached/.test(await text()));
const ext = await text();
rec("Models page separates selective accuracy from overall accuracy and reports false acceptance / rejection",
  /selective accuracy, not overall/.test(ext) && /False rejection rate/.test(ext) && /False acceptance/.test(ext) && /Macro precision \/ recall \/ F1/.test(ext));
await shot("models_external_desktop");

rec("no console errors or exceptions", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
const pass = results.filter((r) => r.ok).length;
console.log(`\n${pass}/${results.length} checks passed`);
fs.writeFileSync(path.join(OUT, "results.json"), JSON.stringify({ pass, total: results.length, results }, null, 2));
ws.close(); proc.kill();
process.exit(pass === results.length ? 0 : 1);
