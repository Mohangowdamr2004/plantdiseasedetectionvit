// V7 master pass: responsive + accessibility sweep with real screenshots (headless Edge over the DevTools protocol; Node 22, no extra packages).
// Real backend, real photographs, nothing mocked. For every width and page it records: horizontal overflow, console errors, broken images, tiny touch targets, h1 count, and a screenshot.
//
//   node qa/master_screens.mjs <abs-out-dir> <abs-repo-root> <base-url> [widths comma-separated] [--no-analysis]
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const [OUT, ROOT, BASE = "http://localhost:5173", WIDTHS_ARG = "375,390,768,1024,1440,1920"] = process.argv.slice(2);
const SKIP_ANALYSIS = process.argv.includes("--no-analysis");
const WIDTHS = WIDTHS_ARG.split(",").map(Number);
const EDGE = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const PORT = Number(process.env.QA_PORT || 9411);
const IMAGE = path.join(ROOT, "ml/realworld/data/plantseg/ps_03732.jpg");   // the V7 'Confirmed disease' demo photograph
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
fs.mkdirSync(OUT, { recursive: true });
const report = { base: BASE, widths: WIDTHS, rows: [], consoleErrors: [] };

const proc = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${PORT}`, "--disable-gpu", "--no-first-run", `--user-data-dir=${path.join(OUT, "profile" + (process.env.REPORT_NAME || ""))}`, "about:blank"], { stdio: "ignore" });
let tab;
for (let i = 0; i < 120; i++) { try { tab = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: "PUT" })).json(); break; } catch { await sleep(500); } }
if (!tab) { console.log("FAIL could not start browser"); process.exit(2); }
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map();
let curKey = "";
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); return; }
  if (d.method === "Runtime.exceptionThrown") report.consoleErrors.push(`${curKey} exception: ${d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text}`.slice(0, 300));
  if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") report.consoleErrors.push(`${curKey} console.error: ${d.params.args.map((a) => a.value || a.description).join(" ")}`.slice(0, 300));
  if (d.method === "Network.responseReceived" && d.params.response.status >= 400 && /\/api\//.test(d.params.response.url)) report.consoleErrors.push(`${curKey} HTTP ${d.params.response.status} ${d.params.response.url}`);
};
const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
for (const m of ["Page.enable", "Runtime.enable", "DOM.enable", "Network.enable"]) await send(m);
const ev = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
const waitFor = async (expr, ms = 20000) => { const t = Date.now(); while (Date.now() - t < ms) { if (await ev(expr)) return true; await sleep(250); } return false; };
const go = async (p) => { await send("Page.navigate", { url: BASE + p }); await sleep(500); await waitFor("document.readyState==='complete'"); await sleep(700); };

async function audit() {
  return ev(`(()=>{
    const de=document.documentElement; const vis=(e)=>{const r=e.getBoundingClientRect();const s=getComputedStyle(e);return r.width>0&&r.height>0&&s.visibility!=='hidden'&&s.display!=='none'};
    const small=[...document.querySelectorAll('a[href],button,input:not([type=hidden]):not([hidden]),select,textarea,summary,[role=button],[role=tab]')].filter(vis).filter(e=>{const r=e.getBoundingClientRect();return r.height<40||r.width<40}).filter(e=>!(e.tagName==='A'&&e.closest('p,li,span,small,h1,h2,h3,td,div.crumbs')&&e.getBoundingClientRect().height<40&&getComputedStyle(e).display==='inline')).map(e=>(e.getAttribute('aria-label')||e.innerText||e.tagName).trim().slice(0,30)+' '+Math.round(e.getBoundingClientRect().width)+'x'+Math.round(e.getBoundingClientRect().height));
    const broken=[...document.images].filter(i=>i.complete&&i.naturalWidth===0&&i.getAttribute('src')).map(i=>i.src.slice(-60));
    const wide=[...document.querySelectorAll('body *')].filter(e=>{const r=e.getBoundingClientRect();return r.right>innerWidth+1&&r.width>0&&!e.closest('.table-wrap,.chat,pre')}).slice(0,4).map(e=>e.tagName+'.'+String(e.className).slice(0,30));
    return {innerWidth, scrollWidth: de.scrollWidth, overflowX: de.scrollWidth>innerWidth+1, h1: document.querySelectorAll('h1').length, broken, smallTargets: small.slice(0,8), nSmall: small.length, wide,
      hasMain: !!document.querySelector('main'), hasNav: !!document.querySelector('nav[aria-label]'), imgsWithoutAlt:[...document.images].filter(i=>!i.hasAttribute('alt')).length, title: document.title};
  })()`);
}
async function shot(name) {
  const lm = await send("Page.getLayoutMetrics");
  const h = Math.min(Math.ceil(lm.result.cssContentSize?.height || lm.result.contentSize.height), 6000);
  const w = Math.ceil(lm.result.cssContentSize?.width || lm.result.contentSize.width);
  const r = await send("Page.captureScreenshot", { format: "jpeg", quality: 68, captureBeyondViewport: true, clip: { x: 0, y: 0, width: w, height: h, scale: 1 } });
  fs.writeFileSync(path.join(OUT, name + ".jpg"), Buffer.from(r.result.data, "base64"));
}
async function visit(width, key, prep) {
  curKey = `${width}:${key}`;
  await prep();
  const a = await audit();
  await shot(`${key}_${width}`);
  report.rows.push({ width, page: key, ...a });
  console.log(`${a.overflowX ? "OVERFLOW" : "ok      "} ${width} ${key} h1=${a.h1} small=${a.nSmall} broken=${a.broken.length}`);
}

for (const width of WIDTHS) {
  await send("Emulation.setDeviceMetricsOverride", { width, height: width < 800 ? 800 : 900, deviceScaleFactor: 1, mobile: width < 800 });
  await visit(width, "dashboard", () => go("/"));
  await visit(width, "detect", () => go("/detect"));
  await visit(width, "capture", () => go("/capture"));
  if (!SKIP_ANALYSIS) {
    await visit(width, "detect_with_image", async () => {
      await go("/detect");
      await waitFor("!!document.querySelector('input[type=file]')");
      const doc = await send("DOM.getDocument");
      const q = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "input[type=file]" });
      await send("DOM.setFileInputFiles", { nodeId: q.result.nodeId, files: [IMAGE] });
      await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 8000);
      await sleep(1500);
    });
    await visit(width, "result_confirmed", async () => {
      await ev("(()=>{const b=document.querySelector('button[type=submit]'); if(b&&!b.disabled) b.click(); return !!b})()");
      await waitFor("location.pathname==='/analysis' && !!document.querySelector('h1')", 120000);
      await sleep(1500);
    });
  }
  await visit(width, "models", async () => { await go("/compare"); await waitFor("document.querySelectorAll('svg.recharts-surface').length>0", 15000); await sleep(800); });
  await visit(width, "assistant", async () => {
    await go("/assistant");
    await waitFor("!!document.querySelector('input[aria-label=\"Your question\"]')", 8000);
    await ev(`(()=>{const i=document.querySelector('input[aria-label="Your question"]');const s=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;s.call(i,'What are the symptoms of tomato late blight?');i.dispatchEvent(new Event('input',{bubbles:true}));return true})()`);
    await sleep(200);
    await ev("document.querySelector('.chat__form button[type=submit]').click()");
    await waitFor("document.querySelectorAll('.msg--bot').length>0", 60000);
    await sleep(600);
  });
  await visit(width, "history", () => go("/history"));
  await visit(width, "about", () => go("/about"));
  await visit(width, "not_found", () => go("/no-such-page"));
  // mobile navigation: the toggle must open a usable menu
  if (width < 1024) {
    await go("/");
    const opened = await ev("(()=>{const b=document.querySelector('button[aria-expanded]'); if(!b) return 'no toggle'; b.click(); return new Promise(r=>setTimeout(()=>r(document.querySelector('.navbar__links').classList.contains('is-open') && [...document.querySelectorAll('.navbar__links a')].filter(a=>a.getBoundingClientRect().height>0).length),50))})()");
    report.rows.push({ width, page: "mobile_nav_toggle", result: opened });
    console.log(`nav toggle ${width}: ${opened}`);
  }
}
// keyboard check on the Detect page: Tab reaches the drop zone, Enter on it is handled (opens the file chooser, so only focusability is asserted)
await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
await go("/detect");
const kb = await ev(`(()=>{const order=[];const els=[...document.querySelectorAll('a,button,[role=button],[role=tab],input:not([hidden]),summary')].filter(e=>e.getBoundingClientRect().width>0);return {focusable: els.length, dropzoneTabbable: !!document.querySelector('.dropzone[tabindex="0"]'), hasVisibleFocusStyle: (()=>{const s=[...document.styleSheets].flatMap(x=>{try{return [...x.cssRules]}catch{return []}}).map(r=>r.cssText).join(' ');return /:focus-visible/.test(s)})()}})()`);
report.keyboard = kb; console.log("keyboard", JSON.stringify(kb));
// remove the history rows this run created (the browser profile's own anonymous id)
const del = await ev("fetch('/api/history',{method:'DELETE',headers:{'X-Client-Id':localStorage.getItem('plantify:clientId')}}).then(r=>r.json()).then(j=>JSON.stringify(j)).catch(e=>String(e))");
report.historyCleanup = del; console.log("history cleanup", del);
fs.writeFileSync(path.join(OUT, process.env.REPORT_NAME || "report.json"), JSON.stringify(report, null, 1));
console.log("console/HTTP errors:", report.consoleErrors.length);
try { ws.close(); } catch {}
proc.kill();
process.exit(0);
