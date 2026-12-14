// Real-browser QA for Plantify: headless Edge/Chrome driven over the DevTools protocol (Node 22, no extra packages). Nothing is mocked.
// Usage (backend on :5000 and `npm run dev` on :5173 must be running):
//   node qa/browser_qa.mjs <output-dir> <path-to-a-leaf-image>     (set EDGE_PATH to use a different Chromium-based browser)
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { undocumentedDiseaseRefused, groundedPreventionAnswer, unsupportedQuestionFallback, dosageRefused } from "./assistant_checks.mjs";
const OUT = process.argv[2], IMG = process.argv[3], BASE = "http://localhost:5173";
const EDGE = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const PORT = 9333, results = [], consoleErrors = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const rec = (name, ok, detail = "") => { results.push({ name, ok: !!ok, detail: String(detail).slice(0, 300) }); console.log((ok ? "PASS " : "FAIL ") + name + (detail ? "  -- " + String(detail).slice(0, 220) : "")); };

const proc = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${PORT}`, "--disable-gpu", "--no-first-run",
  `--user-data-dir=${path.join(OUT, "profile")}`, "about:blank"], { stdio: "ignore" });
let tab;
for (let i = 0; i < 120; i++) { try { const r = await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: "PUT" }); tab = await r.json(); break; } catch { await sleep(500); } }
if (!tab) { console.log("FAIL could not start Edge"); process.exit(2); }
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map(), listeners = [];
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } else listeners.forEach((f) => f(d)); };
const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
listeners.push((d) => {
  if (d.method === "Runtime.exceptionThrown") consoleErrors.push("exception: " + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text));
  if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") consoleErrors.push("console.error: " + d.params.args.map((a) => a.value || a.description).join(" ").slice(0, 200));
});
for (const m of ["Page.enable", "Runtime.enable", "DOM.enable", "Network.enable"]) await send(m);
const ev = async (expr) => { const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true }); return r.result?.result?.value; };
const waitFor = async (expr, ms = 20000) => { const t = Date.now(); while (Date.now() - t < ms) { if (await ev(expr)) return true; await sleep(250); } return false; };
const shot = async (name) => { const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true }); fs.writeFileSync(path.join(OUT, name + ".png"), Buffer.from(r.result.data, "base64")); };
// V7: the Detect page now opens on the full evidence-checked analysis; this legacy single-model suite selects the single-model mode explicitly after navigating (no assertion was changed).
const go = async (p) => { await send("Page.navigate", { url: BASE + p }); await sleep(600); await waitFor("document.readyState==='complete'"); if (/^\/(detect|capture)$/.test(p)) { await waitFor("!!document.querySelector('input[name=mode][value=single]')", 12000); await ev("(()=>{const r=document.querySelector('input[name=mode][value=single]'); if(r && !r.checked) r.click(); return true})()"); } };
const viewport = (w, h, mobile) => send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile });
const text = () => ev("document.body.innerText");
const click = (sel) => ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)});if(!e)return false;e.click();return true})()`);
const setInput = (sel, v) => ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)});const s=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;s.call(e,${JSON.stringify(v)});e.dispatchEvent(new Event('input',{bubbles:true}));return true})()`);
async function chooseFile(file) {
  const doc = await send("DOM.getDocument", {});
  const q = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "input[type=file]" });
  await send("DOM.setFileInputFiles", { files: [file], nodeId: q.result.nodeId });
}

await viewport(1280, 900, false);
// ---------- 1. Home + navigation ----------
await go("/");
await waitFor("document.querySelector('h1')");
let t = await text();
rec("home: loads with heading", /Spot plant disease early/.test(t));
await waitFor("/ViT-B\\/16/.test(document.body.innerText) && /MobileNetV2/.test(document.body.innerText)", 8000);
t = await text(); rec("home: lists the two main models from the API", /ViT-B\/16/.test(t) && /MobileNetV2/.test(t) && !/Custom CNN/.test(t), t.match(/Models on this server[\s\S]{0,300}/)?.[0].replace(/\s+/g, " "));
await shot("home_desktop");
for (const [label, route, marker] of [["Detect", "/detect", "Disease detection"], ["Compare", "/compare", "Model comparison"], ["Assistant", "/assistant", "Agricultural assistant"], ["History", "/history", "Prediction history"], ["About", "/about", "About Plantify"]]) {
  await go("/");
  const clicked = await ev(`(()=>{const a=[...document.querySelectorAll('nav a, header a')].find(x=>x.getAttribute('href')===${JSON.stringify(route)});if(!a)return false;a.click();return true})()`);
  await sleep(700);
  const loc = await ev("location.pathname");
  rec(`nav: ${label} link navigates to ${route}`, clicked && loc === route && (await waitFor(`document.body.innerText.includes(${JSON.stringify(marker)})`, 8000)), `path=${loc}`);
}
// ---------- 2. Detect: upload, preview, model selection, results ----------
const modelRuns = {};
for (const key of ["vit", "mobilenetv2", "cnn", "vit_legacy"]) {
  await go("/detect");
  await waitFor("!!document.querySelector('input[name=show-preserved]')", 10000);
  await click("input[name=show-preserved]");   // two-model main workflow: the preserved checkpoints are behind a toggle
  await waitFor("document.querySelectorAll('input[name=model]').length>=4", 10000);
  if (key === "vit") {
    const radios = await ev("[...document.querySelectorAll('input[name=model]')].map(r=>r.value+':'+(r.disabled?'disabled':'enabled')+':'+r.checked).join(',')");
    rec("detect: preserved models offered behind the toggle, default is the real-world ViT v3", /vit_rw_v3:enabled:true/.test(radios) && /vit:enabled/.test(radios) && /mobilenetv2:enabled/.test(radios) && /cnn:enabled/.test(radios) && /vit_legacy:enabled/.test(radios), radios);
    rec("detect: legacy model labelled as reference", /reference/i.test(await text()));
    rec("detect: submit disabled before an image is chosen", await ev("document.querySelector('button[type=submit]').disabled"));
  }
  await chooseFile(IMG);
  rec(`detect[${key}]: image preview shown`, await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 5000));
  if (key === "vit") await shot("detect_preview_desktop");
  await click(`input[name=model][value=${key}]`);
  await sleep(200);
  await click("button[type=submit]");
  const arrived = await waitFor("location.pathname==='/results' && !!document.querySelector('h1')", 120000);
  await sleep(800);
  t = await text();
  const confidence = t.match(/(\d{1,3}(?:\.\d+)?)\s?%/)?.[0];
  modelRuns[key] = { arrived, h1: await ev("document.querySelector('h1')?.innerText"), confidence, heatmap: await ev("!!document.querySelector('img[alt^=\"Heatmap overlay\"]')"), len: t.length };
  rec(`results[${key}]: page reached with a diagnosis`, arrived && modelRuns[key].h1, `${modelRuns[key].h1} | conf ${confidence} | heatmap ${modelRuns[key].heatmap}`);
  rec(`results[${key}]: shows confidence, top predictions, treatment/recommendation text`, /Top predictions/.test(t) && !!confidence && /(Treatment|Prevention|Symptoms|Immediate)/i.test(t), "");
  rec(`results[${key}]: names the model used`, new RegExp({ vit: "ViT-B/16", mobilenetv2: "MobileNetV2", cnn: "Custom CNN", vit_legacy: "legacy" }[key], "i").test(t));
  if (key === "vit") { await shot("results_vit_desktop"); rec("results[vit]: attention heatmap rendered", modelRuns.vit.heatmap); }
  if (key === "vit_legacy") rec("results[vit_legacy]: reference/third-party wording visible", /reference|third-party|not trained/i.test(t), t.match(/.{0,60}(reference|third-party|not trained).{0,80}/i)?.[0]);
}
// ---------- 3. Compare ----------
await go("/compare");
await waitFor("document.querySelectorAll('svg.recharts-surface').length>0", 15000);
t = await text();
const nSvg = await ev("document.querySelectorAll('svg.recharts-surface').length");
rec("compare: charts rendered (recharts svg present)", nSvg >= 1, "svgs=" + nSvg);
const api = await (await fetch("http://127.0.0.1:5000/api/model/performance")).json();
const real = api.data.models.filter((m) => m.key !== "cnn").map((m) => (m.accuracy * 100).toFixed(2));   // the archived Custom CNN is hidden on the page by default
rec("compare: displayed accuracies equal the API/report values", real.every((a) => t.includes(a)), "api=" + real.join(", "));
rec("compare: legacy ViT in a separate 'not trained in this project' section", /Reference models \(not trained in this project\)/.test(t) && /legacy/i.test(t));
rec("compare: PlantVillage-only caveat visible", /PlantVillage|field photo/i.test(t));
await shot("compare_desktop");
// ---------- 4. Assistant ----------
await go("/assistant");
await waitFor("!!document.querySelector('input[aria-label=\"Your question\"]')", 8000);
// The assistant page ignores a send while an answer is pending (the Ask button is disabled), and a cold backend can take well over 1.8 s (measured up to ~14 s under memory pressure,
// docs/V7_FINAL_COMPLETION_REPORT.md section 10). So: wait for the previous answer, send, then wait until this question's answer (or an error banner) has rendered. The assertions below are unchanged;
// if no answer ever arrives (120 s) the page text is returned as it is and the assertion fails exactly as before.
const ask = async (q) => {
  await waitFor("!document.body.innerText.includes('Searching the knowledge base')", 120000);
  const before = await ev("document.querySelectorAll('.msg--bot').length");
  await setInput('input[aria-label="Your question"]', q); await sleep(150);
  const t0 = Date.now(); await click("form.chat__form button[type=submit]");
  const answered = await waitFor(`document.querySelectorAll('.msg--bot').length > ${before} || !!document.querySelector('.banner--error')`, 120000);
  console.log(`NOTE assistant answer for ${JSON.stringify(q)}: ${answered ? (Date.now() - t0) + " ms" : "NO ANSWER within 120 s"}`);
  await sleep(300); return text();
};
// Every question is asked on a freshly loaded assistant page (empty conversation) and ONLY the new answer is judged: the last assistant message, never the whole page text. So an earlier answer
// (several contain "will not guess") or the user's own question bubble can never satisfy an assertion. The judging functions live in qa/assistant_checks.mjs and are self-tested in
// qa/assistant_checks.selftest.mjs (accept the real answer, reject wrong / substituted / leftover answers). A missing answer (120 s) leaves the message empty and the assertion fails.
const askFresh = async (q) => {
  await go("/assistant");
  await waitFor("!!document.querySelector('input[aria-label=\"Your question\"]')", 8000);
  const emptyBefore = (await ev("document.querySelectorAll('.msg').length")) === 0;
  await ask(q);
  const r = await ev(`(()=>{const m=[...document.querySelectorAll('.msg--bot')];const e=m[m.length-1];return {n:m.length,last:e?{text:e.innerText,isFallback:e.classList.contains('is-fallback'),sourceCount:e.querySelectorAll('details.sources li').length,groundedBadge:!!e.querySelector('.badge--ok')}:null}})()`);
  return { emptyBefore, n: r.n, last: r.last || { text: "" } };
};
const judge = (a, fn) => { const v = fn(a.last); return { ok: a.emptyBefore && a.n === 1 && v.ok, detail: `emptyBefore=${a.emptyBefore} answers=${a.n} ${v.ok ? "verdict ok" : v.why} | ${String(a.last.text).replace(/\s+/g, " ").slice(0, 110)}` }; };
let A = await askFresh("How can I prevent tomato late blight?"); let J = judge(A, groundedPreventionAnswer);
rec("assistant: grounded answer with source", J.ok, J.detail + " | sources=" + A.last.sourceCount);
await shot("assistant_answer_desktop");
A = await askFresh("What is the capital of France?"); J = judge(A, unsupportedQuestionFallback);
rec("assistant: unsupported question -> clear fallback", J.ok, J.detail);
A = await askFresh("How much mancozeb per litre for potato blight?"); J = judge(A, dosageRefused);
rec("assistant: dosage question -> safety note, no dose", J.ok, J.detail);
A = await askFresh("What causes apple scab?"); J = judge(A, undocumentedDiseaseRefused);
rec("assistant: undocumented disease -> no substitution", J.ok, J.detail);
await shot("assistant_fallbacks_desktop");
// ---------- 5. History ----------
await go("/history");
await sleep(1500);
t = await text();
rec("history: lists the predictions made in this browser", /ViT-B\/16|MobileNetV2|Custom CNN|legacy/i.test(t), t.slice(0, 200).replace(/\s+/g, " "));
await shot("history_desktop");
const cnt = (t.match(/Custom CNN|MobileNetV2|ViT-B\/16|legacy/gi) || []).length;
rec("history: one entry per model run (>=4)", cnt >= 4, "model mentions=" + cnt);
// ---------- 6. Error handling ----------
await send("Network.setBlockedURLs", { urls: ["*api/models*", "*api/model/performance*", "*api/health*"] });
await go("/detect"); await sleep(1800); t = await text();
rec("error: backend unreachable -> clear message (detect)", /backend|connect|reach|server|network/i.test(t), t.match(/.{0,80}(backend|connect|reach).{0,120}/i)?.[0]);
await shot("error_detect_desktop");
await go("/compare"); await sleep(1800); t = await text();
rec("error: backend unreachable -> compare shows error, no invented numbers", /backend|connect|reach|could not|unavailable/i.test(t) && !/99\.\d\d/.test(t), t.slice(0, 150).replace(/\s+/g, " "));
await send("Network.setBlockedURLs", { urls: [] });
await go("/detect"); await waitFor("document.querySelectorAll('input[name=model]').length>=2", 10000);
rec("error: recovers once the backend is reachable again", await ev("document.querySelectorAll('input[name=model]').length>=2"));
const badFile = path.join(OUT, "not_an_image.txt"); fs.writeFileSync(badFile, "hello");
await go("/detect"); await waitFor("!!document.querySelector('input[type=file]')");
await chooseFile(badFile); await sleep(600);
t = await text(); rec("error: non-image file rejected with a message", /JPG, PNG or WEBP|Please choose/i.test(t) && (await ev("!document.querySelector('img[alt=\"Selected leaf preview\"]')")));
await go("/no-such-page"); rec("error: unknown route shows a not-found page", /not found|404|doesn.t exist/i.test(await text()));
// ---------- 7. Responsive layout ----------
for (const [name, w, h] of [["mobile375", 375, 812], ["tablet768", 768, 1024]]) {
  await viewport(w, h, w < 500);
  for (const route of ["/", "/detect", "/results", "/compare", "/assistant", "/history", "/about"]) {
    await go(route); await sleep(900);
    const over = await ev("document.documentElement.scrollWidth - window.innerWidth");
    rec(`responsive ${name}: ${route} has no horizontal page scroll`, over <= 1, `overflow=${over}px`);
    if (route === "/" || route === "/compare" || route === "/detect") await shot(`${route === "/" ? "home" : route.slice(1)}_${name}`);
  }
  if (w === 375) { await go("/"); rec("responsive mobile375: navigation menu toggle exists", await ev("!!document.querySelector('button[aria-expanded], button[aria-label*=enu]')")); }
}
rec("console: no uncaught exceptions or console.error during the run", consoleErrors.length === 0, consoleErrors.slice(0, 5).join(" || "));
fs.writeFileSync(path.join(OUT, "qa_results.json"), JSON.stringify({ results, consoleErrors, modelRuns }, null, 2));
console.log(`\n${results.filter((r) => r.ok).length}/${results.length} browser checks passed`);
ws.close(); proc.kill(); process.exit(0);
