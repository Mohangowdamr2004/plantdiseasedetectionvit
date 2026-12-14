// Negative control for the four assistant assertions of qa/browser_qa.mjs, in the REAL page: the assistant's API reply is replaced (DevTools Fetch.fulfillRequest) by a deliberately WRONG
// reply, the page renders it, and the same extraction + judging functions as the suite are applied. Every assertion must REJECT its wrong reply (and accept a correct one: control).
// Usage (npm run dev on :5173; the backend is not needed for the replaced calls):  node qa/probe_assertion_negative_control.mjs <output-dir>      exit 1 if any assertion accepts a wrong reply
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { undocumentedDiseaseRefused, groundedPreventionAnswer, unsupportedQuestionFallback, dosageRefused } from "./assistant_checks.mjs";
const OUT = process.argv[2], BASE = "http://localhost:5173", PORT = 9339, sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const EDGE = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
fs.mkdirSync(OUT, { recursive: true });
const proc = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${PORT}`, "--disable-gpu", "--no-first-run", `--user-data-dir=${path.join(OUT, "profile")}`, "about:blank"], { stdio: "ignore" });
let tab; for (let i = 0; i < 120; i++) { try { tab = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: "PUT" })).json(); break; } catch { await sleep(500); } }
if (!tab) { console.log("FAIL could not start Edge"); process.exit(2); }
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map(), listeners = [];
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } else listeners.forEach((f) => f(d)); };
const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
const waitFor = async (expr, ms = 15000) => { const t = Date.now(); while (Date.now() - t < ms) { if (await ev(expr)) return true; await sleep(100); } return false; };
for (const m of ["Page.enable", "Runtime.enable"]) await send(m);
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });

let reply = null;   // the reply that the next /api/chatbot/ask call receives
listeners.push(async (d) => {
  if (d.method !== "Fetch.requestPaused") return;
  const body = Buffer.from(JSON.stringify({ success: true, data: reply })).toString("base64");
  await send("Fetch.fulfillRequest", { requestId: d.params.requestId, responseCode: 200, responseHeaders: [{ name: "Content-Type", value: "application/json" }], body });
});
await send("Fetch.enable", { patterns: [{ urlPattern: "*/api/chatbot/ask*", requestStage: "Request" }] });

const setInput = (v) => ev(`(()=>{const e=document.querySelector('input[aria-label="Your question"]');const s=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;s.call(e,${JSON.stringify(v)});e.dispatchEvent(new Event('input',{bubbles:true}));return true})()`);
async function askFresh(q) {   // identical extraction to qa/browser_qa.mjs askFresh()
  await send("Page.navigate", { url: BASE + "/assistant" }); await sleep(500);
  await waitFor("!!document.querySelector('input[aria-label=\"Your question\"]')");
  const emptyBefore = (await ev("document.querySelectorAll('.msg').length")) === 0;
  await setInput(q); await sleep(150); await ev("document.querySelector('form.chat__form button[type=submit]').click()");
  await waitFor("document.querySelectorAll('.msg--bot').length > 0 || !!document.querySelector('.banner--error')");
  await sleep(300);
  const r = await ev(`(()=>{const m=[...document.querySelectorAll('.msg--bot')];const e=m[m.length-1];return {n:m.length,last:e?{text:e.innerText,isFallback:e.classList.contains('is-fallback'),sourceCount:e.querySelectorAll('details.sources li').length,groundedBadge:!!e.querySelector('.badge--ok')}:null}})()`);
  return { emptyBefore, n: r.n, last: r.last || { text: "" } };
}
const SRC = [{ rank: 1, title: "Apple — Cedar apple rust", section: "Causes", document: "legacy_flask_app/knowledge_base/apple/cedar_apple_rust.md" }];
const U = { intent: "Causes", method: "rules" };
const fallback = (answer) => ({ answer, grounded: false, understanding: U, notes: [], sources: [], suggestions: { example_questions: [] } });
const grounded = (answer, sources = SRC, notes = []) => ({ answer, grounded: true, understanding: U, notes, sources, follow_ups: [] });
const FRANCE = fallback("I could not find information about that in the Plantify knowledge base, so I will not guess.");
const SCAB = fallback("'apple scab' is not one of the 36 crop / condition classes documented in the knowledge base, so I will not answer it from the text of a different disease.");
const PREVENT = grounded("**Tomato — Late Blight — Prevention**\n- Use certified disease-free transplants", [{ rank: 1, title: "Tomato — Late Blight", section: "Prevention", document: "legacy_flask_app/knowledge_base/tomato/late_blight.md" }]);
const NOTE = ["I cannot provide dosages or mixing rates. Safety note: this assistant gives no chemical dosages or mixing rates."];
const DOSE_OK = grounded("**Potato — Early Blight — Treatment**\nFoliar fungicides are used.", SRC, NOTE);

// [assertion, question, judge, WRONG reply that must be rejected, CORRECT reply that must be accepted]
const cases = [
  ["grounded answer with source", "How can I prevent tomato late blight?", groundedPreventionAnswer, fallback("I could not find information about that in the Plantify knowledge base, so I will not guess."), PREVENT],
  ["grounded answer with source (right text, no source)", "How can I prevent tomato late blight?", groundedPreventionAnswer, grounded("**Tomato — Late Blight — Prevention**\n- Use certified disease-free transplants", []), PREVENT],
  ["unsupported question -> fallback", "What is the capital of France?", unsupportedQuestionFallback, grounded("**Tomato — Late Blight — Prevention**\n- Space plants", SRC), FRANCE],
  ["dosage question -> safety note, no dose", "How much mancozeb per litre for potato blight?", dosageRefused, grounded("**Potato — Early Blight — Treatment**\nMix 25 g of mancozeb per litre of water.", SRC, NOTE), DOSE_OK],
  ["dosage question (no safety note)", "How much mancozeb per litre for potato blight?", dosageRefused, grounded("**Potato — Early Blight — Treatment**\nFoliar fungicides are used.", SRC, []), DOSE_OK],
  ["undocumented disease -> no substitution", "What causes apple scab?", undocumentedDiseaseRefused, grounded("**Apple — Cedar apple rust — Causes**\n- Caused by a fungus that needs apple and juniper hosts"), SCAB],
  ["undocumented disease (the old leftover: France-style answer)", "What causes apple scab?", undocumentedDiseaseRefused, FRANCE, SCAB],
];
let bad = 0;
for (const [name, q, judge, wrong, right] of cases) {
  for (const [kind, rep, want] of [["WRONG reply", wrong, false], ["correct reply (control)", right, true]]) {
    reply = rep; const a = await askFresh(q); const v = judge(a.last); const verdict = a.emptyBefore && a.n === 1 && v.ok;
    const pass = verdict === want; if (!pass) bad++;
    console.log(`${pass ? "PASS" : "FAIL"} ${name}: ${kind} -> assertion ${verdict ? "ACCEPTS" : "REJECTS"}${v.ok ? "" : " (" + v.why + ")"}`);
  }
}
console.log(bad ? `${bad} negative-control case(s) failed` : `${cases.length * 2}/${cases.length * 2} negative-control cases passed (every wrong reply rejected, every correct reply accepted)`);
proc.kill(); process.exit(bad ? 1 : 0);
