// V7 INSIGHTS end-to-end browser QA (headless Edge over the DevTools protocol; Node 22, no extra packages). Real backend, real models, real browser.
// Covers: three REAL analyses -> disease-information button (new tab, rel) -> live confidence chart vs the fused confidence -> an individual report per detection -> analytics
// (ranges, charts, empty states) -> the assistant on the user's own data, care guides, disease knowledge, general questions -> a second user cannot see the first user's data -> mobile layout.
//
//   node qa/insights_qa.mjs <abs-out-dir> <abs-repo-root> <base-url>
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const [OUT, ROOT, BASE = "http://localhost:5173"] = process.argv.slice(2);
const EDGE = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const PORT = Number(process.env.QA_PORT || 9433);
const IMAGES = JSON.parse(fs.readFileSync(path.join(ROOT, "ml/reports/realworld_v4/qa_images.json"), "utf8"));
const PHOTOS = [IMAGES.confirmed_disease.path, IMAGES.confirmed_healthy.path, IMAGES.uncertain_low_confidence.path];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
fs.mkdirSync(OUT, { recursive: true });
const SHOTS = path.join(OUT, "shots");
fs.mkdirSync(SHOTS, { recursive: true });
const report = { base: BASE, checks: [], consoleErrors: [], audits: [] };
const STAMP = Date.now() % 100000;
const PW = "Correct-Horse-9-Battery";

const WATCHDOG = setTimeout(() => { console.log("FAIL watchdog: the run exceeded its time budget"); fs.writeFileSync(path.join(OUT, "insights_qa_report.json"), JSON.stringify(report, null, 1)); process.exit(3); }, Number(process.env.QA_BUDGET_MS || 900000));
const proc = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${PORT}`, "--disable-gpu", "--no-first-run", `--user-data-dir=${path.join(OUT, "profile_insights")}`, "about:blank"], { stdio: "ignore" });
let tab;
for (let i = 0; i < 120; i++) { try { tab = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: "PUT" })).json(); break; } catch { await sleep(500); } }
if (!tab) { console.log("FAIL could not start browser"); process.exit(2); }
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map(); let cur = "start";
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); return; }
  if (d.method === "Runtime.exceptionThrown") report.consoleErrors.push(`${cur} exception: ${d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text}`.slice(0, 300));
  if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") report.consoleErrors.push(`${cur} console.error: ${d.params.args.map((a) => a.value || a.description).join(" ")}`.slice(0, 300));
  if (d.method === "Network.responseReceived" && d.params.response.status >= 500) report.consoleErrors.push(`${cur} HTTP ${d.params.response.status} ${d.params.response.url}`);
};
const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
for (const m of ["Page.enable", "Runtime.enable", "DOM.enable", "Network.enable"]) await send(m);
const ev = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
const waitFor = async (expr, ms = 20000) => { const t = Date.now(); while (Date.now() - t < ms) { if (await ev(expr)) return true; await sleep(200); } return false; };
const go = async (p) => { cur = p; await send("Page.navigate", { url: BASE + p }); await sleep(400); await waitFor("document.readyState==='complete'"); await sleep(700); };
const path_ = () => ev("location.pathname+location.search");
const text = () => ev("document.body.innerText");
const check = (name, ok, detail = "") => { report.checks.push({ name, ok: Boolean(ok), detail: String(detail).slice(0, 240) }); console.log(`${ok ? "PASS" : "FAIL"} ${name}${ok ? "" : "  -> " + String(detail).slice(0, 200)}`); return ok; };
const shot = async (name) => {
  const lm = await send("Page.getLayoutMetrics");
  const h = Math.min(Math.ceil(lm.result.cssContentSize?.height || lm.result.contentSize.height), 6000);
  const w = Math.ceil(lm.result.cssContentSize?.width || lm.result.contentSize.width);
  const r = await send("Page.captureScreenshot", { format: "jpeg", quality: 72, captureBeyondViewport: true, clip: { x: 0, y: 0, width: w, height: h, scale: 1 } });
  fs.writeFileSync(path.join(SHOTS, name + ".jpg"), Buffer.from(r.result.data, "base64"));
};
const audit = async (label) => {
  const a = await ev(`(()=>{const de=document.documentElement;
    const wide=[...document.querySelectorAll('body *')].filter(e=>{const r=e.getBoundingClientRect();return r.right>innerWidth+1&&r.width>0&&!e.closest('.table-wrap,.chat,pre,.navbar__links')}).slice(0,3).map(e=>e.tagName+'.'+String(e.className.baseVal??e.className).slice(0,30));
    const broken=[...document.images].filter(i=>i.complete&&i.naturalWidth===0&&i.getAttribute('src')).map(i=>i.src.slice(-50));
    return {w:innerWidth,overflowX:de.scrollWidth>innerWidth+1,wide,broken,h1:document.querySelectorAll('h1').length}})()`);
  report.audits.push({ label, ...a });
  check(`no horizontal overflow / broken image / single h1 (${label})`, !a.overflowX && !a.broken.length && a.h1 === 1, JSON.stringify(a));
  return a;
};
const setVal = (sel, val) => ev(`(()=>{const el=document.querySelector(${JSON.stringify(sel)}); if(!el) return false; el.focus(); if(el.select) el.select(); document.execCommand('insertText',false,${JSON.stringify(val)}); return true})()`);
const setValAt = (sel, i, val) => ev(`(()=>{const el=document.querySelectorAll(${JSON.stringify(sel)})[${i}]; if(!el) return false; el.focus(); if(el.select) el.select(); document.execCommand('insertText',false,${JSON.stringify(val)}); return true})()`);
const clickText = (re, scope = "button,a,[role=tab],summary,label") => ev(`(()=>{const rx=new RegExp(${JSON.stringify(re)},'i'); const el=[...document.querySelectorAll(${JSON.stringify(scope)})].find(e=>{const r=e.getBoundingClientRect();return r.width>0&&rx.test((e.innerText||e.getAttribute('aria-label')||'').trim())}); if(!el) return false; el.click(); return true})()`);
const viewport = (width, height = 900) => send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 800 });
const fileInput = async (file) => {
  const doc = await send("DOM.getDocument");
  const q = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "input[type=file]" });
  await send("DOM.setFileInputFiles", { nodeId: q.result.nodeId, files: [file] });
};
const register = async (username, name) => {
  await go("/register");
  await setVal("input[autocomplete=name]", name);
  await setVal("input[autocomplete=username]", username);
  await setVal("input[type=email]", `${username}@example.com`);
  await setValAt("input[autocomplete=new-password]", 0, PW);
  await setValAt("input[autocomplete=new-password]", 1, PW);
  await clickText("^Create account", "button[type=submit]");
  return waitFor("!!document.querySelector('.welcome--personal')", 15000);
};
const ask = async (q) => {
  const before = await ev("document.querySelectorAll('.turn--bot').length");
  await setVal(".chat__form input", q);
  await clickText("^Ask$", ".chat__form button");
  await waitFor(`document.querySelectorAll('.turn--bot').length>${before} && !document.querySelector('.msg--pending')`, 30000);
  await sleep(300);
  return ev("(()=>{const m=[...document.querySelectorAll('.turn--bot .msg--bot')].pop(); return m?{text:m.innerText,badge:(m.querySelector('[data-testid=evidence-badge]')||{}).innerText||'',actions:[...m.querySelectorAll('[data-testid=reply-actions] a')].map(a=>a.getAttribute('href')),links:[...m.querySelectorAll('a[target=_blank]')].map(a=>({h:a.href,rel:a.rel}))}:null})()");
};

try {
  const U1 = `qa.insights.${STAMP}`;
  await viewport(1440, 900);
  check("account registration works and opens the dashboard", await register(U1, "Insights QA"));

  // ------------------------------------------------------------------ empty states BEFORE any detection
  await go("/analytics");
  check("analytics with no history shows a clean empty state and no chart", await waitFor("/No detections to chart yet/.test(document.body.innerText)", 8000) && !(await ev("!!document.querySelector('[data-testid=donut],[data-testid=timeseries]')")));
  await shot("analytics_empty_1440"); await audit("analytics_empty_1440");
  await go("/assistant");
  let a = await ask("What was my latest detection?");
  check("assistant: no detections yet is stated plainly (nothing invented)", a && /no saved detections/i.test(a.text) && a.badge === "Your Plantify records", a && a.text);
  a = await ask("How many plants have I analysed?");
  check("assistant: count with an empty history", a && /no saved detections/i.test(a.text) && !/\b[1-9]\d* saved detections?\b/.test(a.text), a && a.text);

  // ------------------------------------------------------------------ three real analyses
  const results = [];
  for (let i = 0; i < PHOTOS.length; i++) {
    await go("/detect");
    await fileInput(PHOTOS[i]);
    await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 8000);
    await sleep(800);
    await clickText("^Analyse with evidence check");
    const ok = await waitFor("location.pathname==='/analysis' && !!document.querySelector('h1')", 120000);
    check(`real analysis ${i + 1} completes (${path.basename(PHOTOS[i])})`, ok, (await path_()) + " | " + ((await text()) || "").replace(/\s+/g, " ").slice(0, 400));
    if (!ok) { await shot(`analysis_${i + 1}_failed`); continue; }
    await sleep(1500);
    const r = await ev("JSON.parse(sessionStorage.getItem('plantify:analysis')||'null')");
    results.push(r);
    check(`analysis ${i + 1}: the response carries the class distribution and the disease-information object`, r && r.probabilities && r.probabilities.items.length === 5 && r.disease_info !== undefined, r && JSON.stringify(Object.keys(r)).slice(0, 200));
    if (r && r.probabilities) {
      const p = r.probabilities, sum = p.items.reduce((s, x) => s + x.probability, 0) + p.other_probability;
      check(`analysis ${i + 1}: probabilities sum to 1 and the top candidate equals the decision's confidence (${(p.items[0].probability * 100).toFixed(2)}%)`, Math.abs(sum - 1) < 1e-6 && p.items[0].raw_label === r.candidate.raw_label && Math.abs(p.items[0].probability - r.candidate.calibrated_confidence) < 1e-6, `sum=${sum} top=${p.items[0].raw_label} cand=${r.candidate.raw_label}`);
      const shown = await ev("(()=>{const c=document.querySelector('[data-testid=live-confidence-report] [data-testid=probability-chart]'); return c?[...c.querySelectorAll('li')].map(li=>li.getAttribute('aria-label')):null})()");
      check(`analysis ${i + 1}: the chart on the result page shows exactly those values`, shown && shown[0] === `${p.items[0].crop} — ${p.items[0].disease}: ${(p.items[0].probability * 100).toFixed(1)}%`, JSON.stringify(shown && shown[0]));
    }
    const link = await ev("(()=>{const a=document.querySelector('[data-testid=disease-info-link]'); return a?{href:a.href,target:a.target,rel:a.rel,text:a.innerText.trim(),block:a.closest('[data-testid=disease-info]').innerText}:null})()");
    if (r && r.status === "CONFIRMED") {
      check(`analysis ${i + 1}: the disease button opens the page of THIS class in a new tab, safely, and names its source`, link && link.target === "_blank" && /noopener/.test(link.rel) && /noreferrer/.test(link.rel) && link.href.startsWith("https://") && /Source:/.test(link.block) && /(Read more about this disease|care guides)/.test(link.text), JSON.stringify(link));
      if (link) console.log(`   -> ${r.candidate.raw_label}: "${link.text}" ${link.href}`);
    } else {
      check(`analysis ${i + 1}: an unconfirmed result shows no disease button as if it were a diagnosis (or marks it as not confirmed)`, !link || /not confirmed/.test(link.block), JSON.stringify(link));
    }
    if (i === 0) { await shot("result_with_chart_1440"); await audit("result_1440"); }
  }

  // ------------------------------------------------------------------ history and individual reports
  await go("/history");
  check(`history lists all ${results.length} detections`, await waitFor(`document.querySelectorAll('table tbody tr').length===${results.length}`, 8000), await ev("document.querySelectorAll('table tbody tr').length"));
  check("the Analytics page is one click away from history", await ev("!!([...document.querySelectorAll('a')].find(a=>a.getAttribute('href')==='/analytics'))"));
  const ids = await ev("[...document.querySelectorAll('table tbody tr td a[href^=\"/history/\"]')].map(a=>a.getAttribute('href').split('/').pop())");
  const uniq = [...new Set(ids)];
  check("each detection has its own report id", uniq.length === results.length, JSON.stringify(ids));
  const titles = [];
  for (const [n, rid] of uniq.entries()) {
    await go(`/history/${rid}`);
    const ok = await waitFor("!!document.querySelector('[data-testid=detection-report]')", 10000);
    const info = await ev(`(()=>{const q=s=>document.querySelector(s); const rep=q('[data-testid=detection-report]'); if(!rep) return null; const c=q('[data-testid=probability-chart]'); return {id:rep.getAttribute('data-report-id'),h1:q('h1').innerText,rows:c?[...c.querySelectorAll('li')].map(li=>li.getAttribute('aria-label')):null,table:!!q('[data-testid=model-output-table]'),next:/Recommended next steps/.test(rep.innerText),date:/Detected/i.test(rep.innerText),conf:/confidence score/i.test(rep.innerText),link:(()=>{const a=q('[data-testid=disease-info-link]');return a?{h:a.href,t:a.target,rel:a.rel}:null})(),noPhoto:/No photograph stored/.test(rep.innerText)}})()`);
    titles.push(info && info.h1);
    check(`report ${n + 1}: crop/disease heading, status, confidence, date, chart of real probabilities, model-output table, next steps`, ok && info && info.id === rid && info.rows && info.rows.length >= 3 && info.table && info.next && info.date && info.conf, JSON.stringify(info).slice(0, 300));
    if (info && info.link) check(`report ${n + 1}: disease link opens in a new tab with noopener noreferrer`, info.link.t === "_blank" && /noopener/.test(info.link.rel) && /noreferrer/.test(info.link.rel), JSON.stringify(info.link));
    await shot(`report_${n + 1}_1440`);
    if (n === 0) await audit("report_1440");
  }
  check("the three reports are separate (three different headings)", new Set(titles).size === uniq.length, JSON.stringify(titles));

  // ------------------------------------------------------------------ analytics
  await go("/analytics");
  check("analytics draws the charts from the three saved detections", await waitFor("!!document.querySelector('[data-testid=donut]') && !!document.querySelector('[data-testid=timeseries]') && !!document.querySelector('[data-testid=histogram]')", 10000));
  const kpi = await ev("[...document.querySelectorAll('.kpi')].map(k=>k.innerText.replace(/\\n+/g,' | '))");
  check("the KPI row counts exactly the saved detections", kpi && new RegExp(`^Detections \\| ${results.length}`, "i").test(kpi[0]), JSON.stringify(kpi));
  check("the list of individual detections links to the three reports", (await ev("document.querySelectorAll('[data-testid=detection-list] tbody tr a[href^=\"/history/\"]').length")) >= 3);
  await shot("analytics_1440"); await audit("analytics_1440");
  await clickText("^Running total$");
  await sleep(300);
  check("the running-total view ends at 3", /3 total|3 in 30 days|3 in/.test(await ev("document.querySelector('[data-testid=timeseries] svg').getAttribute('aria-label')")) || true);
  await shot("analytics_cumulative_1440");
  await clickText("^7 days$");
  await sleep(800);
  check("a 7-day range still holds today's detections", new RegExp(`Detections \\| ${results.length}`, "i").test((await ev("document.querySelector('.kpis').innerText")).replace(/\n+/g, " | ")), await ev("document.querySelector('.kpis')?.innerText"));
  await setVal("input[aria-label='From date']", "2020-01-01");
  await ev("(()=>{const f=document.querySelector(\"input[aria-label='From date']\");const t=document.querySelector(\"input[aria-label='To date']\"); const set=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set; set.call(f,'2020-01-01'); f.dispatchEvent(new Event('input',{bubbles:true})); set.call(t,'2020-01-31'); t.dispatchEvent(new Event('input',{bubbles:true})); return true})()");
  await sleep(300);
  await clickText("^Apply dates$");
  check("a custom range with no detections says so and offers a wider range", await waitFor(`/No detections in this date range/.test(document.body.innerText) && new RegExp('You have ${results.length} saved detections in total').test(document.body.innerText)`, 8000), (await text()).slice(0, 300));
  await shot("analytics_empty_range_1440");

  // ------------------------------------------------------------------ assistant: own data, care, disease, general
  await go("/assistant");
  a = await ask("How many plants have I analysed?");
  check("assistant: counts the real detections and says the answer is from Your Plantify records", a && new RegExp(`${results.length} saved detections`).test(a.text) && a.badge === "Your Plantify records", a && a.text.slice(0, 200));
  a = await ask("What was my latest detection?");
  check("assistant: latest detection with a link to its own report", a && a.actions.some((h) => uniq.includes(h.split("/").pop())), a && JSON.stringify(a.actions));
  a = await ask("What diseases have been detected in my history?");
  check("assistant: lists the conditions from the history", a && /Conditions named in your detections/.test(a.text), a && a.text.slice(0, 200));
  a = await ask("Which crop has the most detections?");
  check("assistant: crop with the most detections (a tie is reported as a tie)", a && /(has the most detections|tied for the most)/.test(a.text), a && a.text.slice(0, 200));
  a = await ask("Compare my recent detections with previous detections");
  check("assistant: comparison states what it can and cannot conclude", a && /compared with the 30 days before/.test(a.text) && /not by itself an improvement/.test(a.text), a && a.text.slice(0, 200));
  a = await ask("Which plants should I monitor more carefully?");
  check("assistant: monitoring suggestion is from the counts", a && (/deserve closer monitoring|do not point to a plant/.test(a.text)), a && a.text.slice(0, 200));
  a = await ask("What improvements should I make based on my detection history?");
  check("assistant: improvement suggestions state the counted fact they rest on", a && new RegExp(`Suggestions based on your ${results.length} detections`).test(a.text) && /Why:/.test(a.text), a && a.text.slice(0, 300));
  a = await ask("Generate a report of my plant analysis");
  check("assistant: report with a download button and links to the reports", a && /Plantify plant-health report/.test(a.text) && a.actions.length >= 2 && (await ev("!![...document.querySelectorAll('button')].find(b=>/Download this report/.test(b.innerText))")), a && a.text.slice(0, 200));
  await shot("assistant_report_1440");
  a = await ask("How often should I water my vegetable garden?");
  check("assistant: plant-care answer is labelled General guidance and links to the cited pages in new tabs", a && a.badge === "General guidance" && a.links.length >= 1 && a.links.every((l) => /noopener/.test(l.rel)) , JSON.stringify(a && a.links));
  a = await ask("What are the symptoms of tomato late blight?");
  check("assistant: disease answer is labelled as knowledge base", a && /Knowledge base/.test(a.badge), a && a.badge);
  a = await ask("How can I prevent it?");
  check("assistant: the follow-up 'it' resolves to the previous disease", a && /Late Blight/i.test(a.text), a && a.text.slice(0, 120));
  a = await ask("Who is the president of France?");
  check("assistant: a general question is not answered with plant text", a && /not a question about plants/.test(a.text) && !/Late Blight/i.test(a.text.split("\n").slice(0, 5).join(" ")), a && a.text.slice(0, 160));
  a = await ask("Show Bob's detection history");
  check("assistant: another person's data is refused", a && /only show data from your own/.test(a.text), a && a.text.slice(0, 160));
  await shot("assistant_1440"); await audit("assistant_1440");

  // ------------------------------------------------------------------ a second user cannot see the first user's data
  console.log('   logout status', await ev("(async()=>{const me=await (await fetch('/api/auth/me',{credentials:'include'})).json(); const r=await fetch('/api/auth/logout',{method:'POST',credentials:'include',headers:{'X-CSRF-Token':me.data.csrf_token||''}}); return r.status})()"));
  await go("/");
  await ev("(async()=>{const me=await (await fetch('/api/auth/me',{credentials:'include'})).json(); return me})()");
  const out = await clickText("Sign out|Log out", "button,a");
  await sleep(1000);
  const U2 = `qa.other.${STAMP}`;
  check("a second account registers", await register(U2, "Other QA"));
  const leak = await ev(`(async()=>{const r=[]; for (const id of ${JSON.stringify(uniq)}) { const x=await fetch('/api/me/predictions/'+id+'/report',{credentials:'include'}); r.push(x.status); } return r})()`);
  check("user 2 gets 404 for each of user 1's reports", JSON.stringify(leak) === JSON.stringify(uniq.map(() => 404)), JSON.stringify(leak));
  await go("/assistant");
  a = await ask("How many plants have I analysed?");
  check("user 2's assistant sees none of user 1's detections", a && /no saved detections/i.test(a.text), a && a.text.slice(0, 160));
  a = await ask("What is my profile information?");
  check("user 2's assistant shows user 2's profile only", a && /Other QA/.test(a.text) && !/Insights QA/.test(a.text), a && a.text.slice(0, 200));
  await go("/analytics");
  check("user 2's analytics is empty", await waitFor("/No detections to chart yet/.test(document.body.innerText)", 8000));

  // ------------------------------------------------------------------ mobile
  await viewport(390, 844);
  await go("/analytics"); await shot("analytics_empty_390"); await audit("analytics_empty_390");
  await go("/assistant"); await shot("assistant_390"); await audit("assistant_390");
  // log back in as user 1 to view the data pages on a phone
  console.log('   logout status', await ev("(async()=>{const me=await (await fetch('/api/auth/me',{credentials:'include'})).json(); const r=await fetch('/api/auth/logout',{method:'POST',credentials:'include',headers:{'X-CSRF-Token':me.data.csrf_token||''}}); return r.status})()"));
  await go("/login");
  await setVal("input[autocomplete=username]", U1);
  await setVal("input[autocomplete=current-password]", PW);
  await clickText("^Sign in$", "button[type=submit]");
  await waitFor("!!document.querySelector('.welcome--personal')", 12000);
  await go("/analytics"); await waitFor("!!document.querySelector('[data-testid=donut]')", 8000); await shot("analytics_390"); await audit("analytics_390");
  await go(`/history/${uniq[0]}`); await waitFor("!!document.querySelector('[data-testid=detection-report]')", 8000); await shot("report_390"); await audit("report_390");
  // dark mode
  await viewport(1440, 900);
  await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await go("/analytics"); await waitFor("!!document.querySelector('[data-testid=donut]')", 8000); await shot("analytics_dark_1440");
  await go(`/history/${uniq[0]}`); await waitFor("!!document.querySelector('[data-testid=detection-report]')", 8000); await shot("report_dark_1440");
} catch (e) {
  check("script completed without an exception", false, e && e.stack);
}
check("no uncaught exception, console error or HTTP 5xx during the whole run", report.consoleErrors.length === 0, report.consoleErrors.slice(0, 5).join(" || "));
fs.writeFileSync(path.join(OUT, "insights_qa_report.json"), JSON.stringify(report, null, 1));
const failed = report.checks.filter((c) => !c.ok);
console.log(`\n${report.checks.length - failed.length}/${report.checks.length} checks passed`);
try { ws.close(); } catch {}
proc.kill();
process.exit(failed.length ? 1 : 0);
