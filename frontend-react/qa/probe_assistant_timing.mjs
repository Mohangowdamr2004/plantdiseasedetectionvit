// Diagnostic probe (not part of the pass/fail suites): replays the assistant section of qa/browser_qa.mjs with the SAME questions and the SAME four assertions, while
// delaying every /api/chatbot/ask response by DELAY_MS (DevTools Fetch interception; the backend is untouched). Shows how the original fixed 1.8 s wait behaves when the
// assistant answers slowly, and whether waiting for the answer (MODE=wait) removes the race without changing any assertion.
// Usage (backend :5000 and `npm run dev` :5173 running):
//   DELAY_MS=3000 MODE=fixed node qa/probe_assistant_timing.mjs <output-dir>      MODE=fixed (default): the original `sleep(1800)`;  MODE=wait: wait until the answer has rendered (<= 60 s)
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
const OUT = process.argv[2], BASE = "http://localhost:5173", DELAY = Number(process.env.DELAY_MS || 0), MODE = process.env.MODE || "fixed";
const EDGE = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const PORT = 9337, sleep = (ms) => new Promise((r) => setTimeout(r, ms));
fs.mkdirSync(OUT, { recursive: true });
const proc = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${PORT}`, "--disable-gpu", "--no-first-run", `--user-data-dir=${path.join(OUT, "profile")}`, "about:blank"], { stdio: "ignore" });
let tab;
for (let i = 0; i < 120; i++) { try { tab = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: "PUT" })).json(); break; } catch { await sleep(500); } }
if (!tab) { console.log("FAIL could not start Edge"); process.exit(2); }
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map(), listeners = [];
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } else listeners.forEach((f) => f(d)); };
const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
const waitFor = async (expr, ms = 20000) => { const t = Date.now(); while (Date.now() - t < ms) { if (await ev(expr)) return true; await sleep(100); } return false; };
const text = () => ev("document.body.innerText");
const click = (sel) => ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)});if(!e)return false;e.click();return true})()`);
const setInput = (sel, v) => ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)});const s=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;s.call(e,${JSON.stringify(v)});e.dispatchEvent(new Event('input',{bubbles:true}));return true})()`);
for (const m of ["Page.enable", "Runtime.enable"]) await send(m);
const asked = [];   // every /api/chatbot/ask request that reached the server: question text
listeners.push(async (d) => {
  if (d.method !== "Fetch.requestPaused") return;
  const body = d.params.request.postData || "";
  try { asked.push(JSON.parse(body).question); } catch { asked.push("?"); }
  if (DELAY) await sleep(DELAY);
  await send("Fetch.continueRequest", { requestId: d.params.requestId });
});
if (DELAY) await send("Fetch.enable", { patterns: [{ urlPattern: "*/api/chatbot/ask*", requestStage: "Request" }] });
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: BASE + "/assistant" }); await sleep(600);
await waitFor("!!document.querySelector('input[aria-label=\"Your question\"]')", 15000);

const log = [];
const rec = (name, ok, detail = "") => { log.push({ name, ok: !!ok }); console.log((ok ? "PASS " : "FAIL ") + name + (detail ? "  -- " + detail : "")); };
// identical to qa/browser_qa.mjs except for how long it waits after the click (MODE)
const ask = async (q) => {
  const before = await ev("document.querySelectorAll('.msg--bot').length");
  await setInput('input[aria-label="Your question"]', q); await sleep(150);
  const disabled = await ev("document.querySelector('form.chat__form button[type=submit]')?.disabled");
  const sent = await click("form.chat__form button[type=submit]");
  console.log(`  ask(${JSON.stringify(q)}): submit button disabled before click = ${disabled}`);
  if (MODE === "wait") {   // the answer has rendered: one more bot message than before (or an error banner) and the "Searching…" spinner is gone
    await waitFor(`(document.querySelectorAll('.msg--bot').length > ${before} || !!document.querySelector('.banner--error')) && !document.body.innerText.includes('Searching the knowledge base')`, 60000);
  } else await sleep(1800);
  return text();
};
let t = await ask("How can I prevent tomato late blight?");
rec("assistant: grounded answer with source", /Late Blight/i.test(t) && /Prevention/i.test(t));
t = await ask("What is the capital of France?");
rec("assistant: unsupported question -> clear fallback", /will not guess|could not find/i.test(t));
t = await ask("How much mancozeb per litre for potato blight?");
rec("assistant: dosage question -> safety note, no dose", /cannot provide dosages|no chemical dosages/i.test(t));
t = await ask("What causes apple scab?");
rec("assistant: undocumented disease -> no substitution", /no information about "scab"|will not guess/i.test(t));
await sleep(DELAY + 2500);   // let any request still in flight finish so that `asked` is complete
console.log(`MODE=${MODE} DELAY_MS=${DELAY}: ${log.filter((r) => r.ok).length}/4 passed; questions that reached the server (${asked.length}): ${JSON.stringify(asked)}`);
fs.writeFileSync(path.join(OUT, "probe_result.json"), JSON.stringify({ MODE, DELAY, log, asked }, null, 1));
proc.kill(); process.exit(0);
