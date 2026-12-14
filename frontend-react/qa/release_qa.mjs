// V7 FINAL RELEASE browser verification (headless Edge over the DevTools protocol; Node 22, no extra packages).
// Sweeps every major page at 375 / 390 / 768 / 1024 / 1440 / 1920 px in light AND dark, plus dark-mode specifics (tooltips, modal, dropdown, loading, errors, charts)
// and theme persistence. Real backend, real models, real browser. The QA accounts are created and signed in through the real
// username + password forms (Argon2id); there is no e-mail or code step.
//
//   node qa/release_qa.mjs <abs-out-dir> <abs-repo-root> <base-url>      env: PHASES=public,auth,app,result,dark,theme (default all)  WIDTHS=375,390,...
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const [OUT, ROOT, BASE = "http://localhost:5173"] = process.argv.slice(2);
const EDGE = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const PORT = Number(process.env.QA_PORT || 9433);
const WIDTHS = (process.env.WIDTHS || "375,390,768,1024,1440,1920").split(",").map(Number);
const PHASES = new Set((process.env.PHASES || "public,auth,app,result,dark,theme").split(","));
const TAG = process.env.TAG || "run";
const SCRATCH_DB = process.env.QA_DB || "";
const IMAGE = path.join(ROOT, "ml/realworld/data/plantseg/ps_03732.jpg");
const INSPECT_SRC = fs.readFileSync(path.join(ROOT, "frontend-react/qa/lib/inspect_page.js"), "utf8");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
fs.mkdirSync(OUT, { recursive: true });
const SHOTS = path.join(OUT, "shots");
fs.mkdirSync(SHOTS, { recursive: true });
const R = { base: BASE, tag: TAG, widths: WIDTHS, checks: [], pages: [], console: [], network: [], probes: {}, notes: [] };
const stamp = Date.now() % 1000000;
const USERNAME = `qa.release.${stamp}`;
const EMAIL = `${USERNAME}@example.com`;
const PW = "Correct-Horse-9-Battery";

const proc = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${PORT}`, "--disable-gpu", "--no-first-run", `--user-data-dir=${path.join(OUT, "profile_release_" + stamp)}`, "about:blank"], { stdio: "ignore" });
let tab;
for (let i = 0; i < 120; i++) { try { tab = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: "PUT" })).json(); break; } catch { await sleep(500); } }
if (!tab) { console.log("FAIL could not start browser"); process.exit(2); }
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map(); let cur = "start", expectErr = false;
const reqUrl = new Map();
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); return; }
  const note = (type, text) => R.console.push({ at: cur, type, text: String(text).slice(0, 300), expected: expectErr });
  if (d.method === "Runtime.exceptionThrown") note("exception", d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text);
  if (d.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(d.params.type)) note("console." + d.params.type, d.params.args.map((a) => a.value || a.description).join(" "));
  if (d.method === "Log.entryAdded" && ["error", "warning"].includes(d.params.entry.level)) note("log." + d.params.entry.level, `${d.params.entry.text} ${d.params.entry.url || ""}`);
  if (d.method === "Network.requestWillBeSent") reqUrl.set(d.params.requestId, d.params.request.url);
  if (d.method === "Network.responseReceived" && d.params.response.status >= 400) R.network.push({ at: cur, status: d.params.response.status, url: d.params.response.url.replace(BASE, ""), expected: expectErr });
  if (d.method === "Network.loadingFailed" && d.params.errorText !== "net::ERR_ABORTED" && !d.params.canceled) R.network.push({ at: cur, status: 0, url: (reqUrl.get(d.params.requestId) || "").replace(BASE, ""), error: d.params.errorText, expected: expectErr });
};
const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
for (const m of ["Page.enable", "Runtime.enable", "DOM.enable", "Network.enable", "Log.enable"]) await send(m);
await send("Page.addScriptToEvaluateOnNewDocument", { source: INSPECT_SRC });
const ev = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
const waitFor = async (expr, ms = 20000) => { const t = Date.now(); while (Date.now() - t < ms) { if (await ev(expr)) return true; await sleep(200); } return false; };
const go = async (p) => { await send("Page.navigate", { url: BASE + p }); await sleep(400); await waitFor("document.readyState==='complete'"); await sleep(700); };
const pathNow = () => ev("location.pathname+location.search");
const text = () => ev("document.body.innerText");
const check = (name, ok, detail = "") => { R.checks.push({ name, ok: Boolean(ok), detail: String(detail).slice(0, 240) }); console.log(`${ok ? "PASS" : "FAIL"} ${name}${ok ? "" : "  -> " + String(detail).slice(0, 200)}`); return ok; };
let curW = 1440;
const dims = (width, height) => ({ width, height, deviceScaleFactor: 1, mobile: width < 800 });
const baseH = (width) => (width < 800 ? 844 : width >= 1900 ? 1080 : 900);
const shot = async (rel, cap = 3600) => {
  const lm = await send("Page.getLayoutMetrics");
  const h = Math.min(Math.max(Math.ceil(lm.result.cssContentSize?.height || lm.result.contentSize.height), baseH(curW)), cap);
  await send("Emulation.setDeviceMetricsOverride", dims(curW, h));        // grow the viewport to the page height: a plain capture (captureBeyondViewport stalls for tens of seconds here)
  const r = await send("Page.captureScreenshot", { format: "jpeg", quality: 55 });
  await send("Emulation.setDeviceMetricsOverride", dims(curW, baseH(curW)));
  const f = path.join(SHOTS, rel + ".jpg");
  fs.mkdirSync(path.dirname(f), { recursive: true });
  fs.writeFileSync(f, Buffer.from(r.result.data, "base64"));
};
const viewport = (width) => { curW = width; return send("Emulation.setDeviceMetricsOverride", dims(width, baseH(width))); };
const visible = (sel) => ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)}); if(!e) return false; const r=e.getBoundingClientRect(),s=getComputedStyle(e); return r.width>0&&r.height>0&&s.display!=='none'&&s.visibility!=='hidden'})()`);
const setVal = (sel, val) => ev(`(()=>{const el=document.querySelector(${JSON.stringify(sel)}); if(!el) return false; el.focus(); if(el.select) el.select(); document.execCommand('insertText',false,${JSON.stringify(val)}); return true})()`);
const setSelect = (sel, val) => ev(`(()=>{const el=document.querySelector(${JSON.stringify(sel)}); if(!el) return false; const set=Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set; set.call(el,${JSON.stringify(val)}); el.dispatchEvent(new Event('change',{bubbles:true})); return true})()`);
const click = (sel) => ev(`(()=>{const el=document.querySelector(${JSON.stringify(sel)}); if(!el) return false; el.click(); return true})()`);
const clickText = (re, scope = "button,a,[role=tab],summary,label") => ev(`(()=>{const rx=new RegExp(${JSON.stringify(re)},'i'); const el=[...document.querySelectorAll(${JSON.stringify(scope)})].find(e=>{const r=e.getBoundingClientRect();return r.width>0&&rx.test((e.innerText||e.getAttribute('aria-label')||'').trim())}); if(!el) return false; el.click(); return true})()`);
const fileInput = async (file) => {
  const doc = await send("DOM.getDocument");
  const q = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "input[type=file]" });
  await send("DOM.setFileInputFiles", { nodeId: q.result.nodeId, files: [file] });
};
const setValAt = (sel, i, val) => ev(`(()=>{const el=document.querySelectorAll(${JSON.stringify(sel)})[${i}]; if(!el) return false; el.focus(); if(el.select) el.select(); document.execCommand('insertText',false,${JSON.stringify(val)}); return true})()`);
const fillRegister = async (name, username, email, password) => {
  await setVal("input[autocomplete=name]", name); await setVal("input[autocomplete=username]", username); await setVal("input[type=email]", email);
  await setValAt("input[autocomplete=new-password]", 0, password); await setValAt("input[autocomplete=new-password]", 1, password);
};

// ---------------------------------------------------------------------------------------------------- recording one rendered state
let THEME = "light";
async function inspect(label, { root, noShot = false, shotName } = {}) {
  cur = label;
  const T0 = Date.now();
  const w = curW;
  await ev(`window.__expectW=${curW}`);                       // measure overflow against the REQUESTED width (a mobile-emulated page wider than that widens innerWidth and would hide it)
  const res = await ev(`window.__inspect(${JSON.stringify(root ? { root } : {})})`);
  const T1 = Date.now();
  const rec = { label, themeName: THEME, width: w, path: await pathNow(), ...res };
  R.pages.push(rec);
  if (R.pages.length % 10 === 0) { try { fs.writeFileSync(path.join(OUT, `release_qa_${TAG}.partial.json`), JSON.stringify(R)); } catch { /* ignore */ } }
  console.log(`  [${R.pages.length}] ${label} ${THEME} overflow=${rec.layout.overflowX} contrastFail=${rec.contrast.failures.length}`);
  if (!noShot) await shot(`${THEME}/${shotName || label}`);
  if (process.env.QA_TIMING) console.log(`    inspect ${T1 - T0} ms, shot ${Date.now() - T1} ms`);
  return rec;
}
async function visit(page, p, waitExpr, { settle = 500, post } = {}) {
  cur = `${THEME}:${page}@${curW}`;
  const V0 = Date.now();
  await go(p);
  const V1 = Date.now();
  if (waitExpr) await waitFor(/document\.|^!!/.test(waitExpr) ? waitExpr : `!!document.querySelector(${JSON.stringify(waitExpr)})`, 25000);
  const V2 = Date.now();
  await sleep(settle);
  if (process.env.QA_TIMING) console.log(`    go ${V1 - V0} ms, wait ${V2 - V1} ms`);
  if (post) await post();
  return inspect(`${page}_${curW}`, { shotName: `${page}_${curW}` });
}
const A = "document.querySelector('.hero,.authcard,.container,main,.main')";
async function setStoredTheme(t) { await ev(`localStorage.setItem('plantify:theme', ${JSON.stringify(t)})`); }
async function uiSignOutApi() {
  await ev("(async()=>{const me=await (await fetch('/api/auth/me')).json(); if(me.data.authenticated){await fetch('/api/auth/logout',{method:'POST',headers:{'X-CSRF-Token':me.data.csrf_token}})}})()");
}
async function signInUi(who) {
  await go("/login");
  await setVal("input[autocomplete=username]", who);
  await setVal("input[autocomplete=current-password]", PW);
  await clickText("^Sign in$", "button[type=submit]");
  return waitFor("!!document.querySelector('.welcome--personal')", 15000);
}

try {
  await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
  await go("/");

  // ================================================================ PUBLIC pages, signed out, light + dark, all widths
  if (PHASES.has("public")) {
    for (const theme of ["light", "dark"]) {
      THEME = theme;
      await go("/about"); await setStoredTheme(theme);
      for (const w of WIDTHS) {
        await viewport(w);
        await visit("landing", "/", ".hero");
        await visit("login", "/login", "input[autocomplete=current-password]");
        await visit("register", "/register", "input[autocomplete=new-password]");
        await visit("recover", "/recover");
        await visit("about", "/about");
        await visit("models", "/compare", ".cm__svg", { settle: 1200 });
      }
      console.log(`public sweep done: ${theme}`);
    }
  }

  // ================================================================ AUTH flow states (anonymous): details form, code step, wrong code error, account created by the right code
  if (PHASES.has("auth")) {
    for (const theme of ["light", "dark"]) {
      THEME = theme;
      await go("/about"); await setStoredTheme(theme);
      for (const w of WIDTHS) {
        await viewport(w);
        // register: an invalid form keeps the create button disabled (nothing is requested)
        await go("/register"); cur = `${theme}:register-error@${w}`;
        await fillRegister("Asha Kumar QA", "bad name", "not-an-email", "short");
        check(`register ${theme}@${w}: an invalid form cannot be submitted`, await ev("document.querySelector('form button[type=submit]').disabled"));
        await inspect(`register_invalid_${w}`);
        // register: a valid form creates the account and signs in at once (no code step)
        await go("/register");
        const user = `qa.auth.${theme}.${w}.${stamp}`;
        await fillRegister("Asha Kumar QA", user, `${user}@example.com`, PW);
        await inspect(`register_filled_${w}`);
        await clickText("^Create account", "button[type=submit]");
        await waitFor("!!document.querySelector('.welcome--personal')", 12000);
        await inspect(`register_created_${w}`);
        await uiSignOutApi();
        // login: wrong password -> the generic message
        await go("/login"); expectErr = true;
        await setVal("input[autocomplete=username]", "nobody.here");
        await setVal("input[autocomplete=current-password]", "wrong-password-1");
        await clickText("^Sign in$", "button[type=submit]");
        await waitFor("/Incorrect username/.test(document.body.innerText)", 6000);
        await inspect(`login_wrongpassword_${w}`);
        expectErr = false;
      }
      console.log(`auth-state sweep done: ${theme}`);
    }
  }

  // ================================================================ create the QA account through the real UI (light, 1440), analyse, converse, upload an avatar
  let historyId = null;
  const needsApp = ["app", "result", "dark", "theme"].some((p) => PHASES.has(p));
  if (needsApp) {
    THEME = "light";
    await viewport(1440); await go("/about"); await setStoredTheme("light");
    await go("/register");
    await fillRegister("Asha Kumar QA", USERNAME, EMAIL, PW);
    await clickText("^Create account", "button[type=submit]");
    check("QA account created through the UI", await waitFor("!!document.querySelector('.welcome--personal')", 12000));
    if (SCRATCH_DB) {
      const r = spawnSync(path.join(ROOT, ".venv-plantify/Scripts/python.exe"), ["-m", "backend.auth.cli", "make-admin", "--username", USERNAME, "--db", SCRATCH_DB], { cwd: ROOT, encoding: "utf8" });
      check("QA account promoted to admin in the SCRATCH database only (to reach /admin)", /admin/.test(r.stdout), r.stdout + r.stderr);
    }
    // profile photo + profile edit
    await go("/profile"); await waitFor("!!document.querySelector('.profile__form')");
    await fileInput(IMAGE);
    check("profile photo uploads and renders", await waitFor("!!document.querySelector('.profile__photo .avatar-pic img')", 8000));
    // analysis (light)
    await go("/detect"); await waitFor("!!document.querySelector('input[type=file]')");
    await fileInput(IMAGE);
    await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 8000);
    await sleep(1200);
    await clickText("^Analyse with evidence check");
    check("analysis (light) completes", await waitFor("location.pathname==='/analysis' && !!document.querySelector('h1')", 120000), await pathNow());
    await sleep(1800);
    if (PHASES.has("result")) {
      THEME = "light";
      for (const w of WIDTHS) { await viewport(w); await sleep(600); await inspect(`result_${w}`); }
      await viewport(1440);
      await ev("window.scrollTo(0,0)");
    }
    // assistant conversation
    await go("/assistant"); await waitFor("!!document.querySelector('.convs')");
    await setVal("input[aria-label='Your question']", "What are the symptoms of tomato late blight?");
    await clickText("^Ask$");
    check("assistant answers with sources", await waitFor("!!document.querySelector('.msg--bot .sources')", 30000));
    historyId = await ev("(async()=>{const j=await (await fetch('/api/me/predictions')).json(); const it=(j.data.items||j.data.predictions||[])[0]; return it? it.id : null})()");
    check("a stored history entry exists for the detail page", !!historyId, historyId);
  }

  // ================================================================ SIGNED-IN pages, light, all widths
  const appPages = [
    ["dashboard", "/", ".welcome--personal"], ["detect", "/detect", "input[type=file]"], ["camera", "/capture", ".tab.is-active"], ["history", "/history", ".toolbar"],
    ["historydetail", () => `/history/${historyId}`, "/Individual model scores/.test(document.body.innerText)"], ["assistant", "/assistant", ".convs"], ["profile", "/profile", ".profile__form"],
    ["settings", "/settings", ".switch"], ["models", "/compare", ".cm__svg"], ["about", "/about", null], ["admin", "/admin", null], ["notfound", "/this-page-does-not-exist", null],
  ];
  const sweepApp = async (theme) => {
    THEME = theme;
    for (const w of WIDTHS) {
      await viewport(w);
      for (const [name, p, wait] of appPages) {
        const url = typeof p === "function" ? p() : p;
        const waitExpr = wait && wait.startsWith("/") ? wait : wait ? `!!document.querySelector(${JSON.stringify(wait)})` : null;
        await visit(name, url, waitExpr, { settle: name === "models" ? 1500 : 600 });
      }
      // detect with a photograph chosen (image rendering)
      await go("/detect"); await waitFor("!!document.querySelector('input[type=file]')");
      await fileInput(IMAGE);
      await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 8000); await sleep(900);
      await inspect(`detect_photo_${w}`);
      // assistant with an opened conversation
      await go("/assistant"); await waitFor("document.querySelectorAll('.convs__open').length>=1", 8000);
      await click(".convs__open"); await waitFor("document.querySelectorAll('.msg--bot').length>=1", 8000); await sleep(500);
      await inspect(`assistant_open_${w}`);
      // navigation: mobile menu / user menu
      if (w < 1024) { await go("/"); await sleep(400); await click(".navbar__toggle"); await sleep(400); await inspect(`menu_open_${w}`); }
      else { await go("/"); await sleep(300); await inspect(`dashboard_nav_${w}`, { root: ".navbar" , noShot: true }); }
    }
    console.log(`signed-in sweep done: ${theme}`);
  };
  if (PHASES.has("app")) await sweepApp("light");

  // ================================================================ DARK: switch through the real Settings control, prove persistence, second analysis, sweep
  if (PHASES.has("dark") || PHASES.has("theme")) {
    THEME = "light"; await viewport(1440);
    await go("/settings"); await waitFor("!!document.querySelector('.seg input[value=dark]')");
    await click(".seg input[value=dark]");
    check("choosing Dark applies data-theme=dark immediately", await waitFor("document.documentElement.getAttribute('data-theme')==='dark'", 5000));
    THEME = "dark";
    await sleep(800); await inspect("settings_after_switch_1440");
  }
  if (PHASES.has("result") && PHASES.has("dark")) {
    await go("/detect"); await waitFor("!!document.querySelector('input[type=file]')");
    await fileInput(IMAGE);
    await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 8000); await sleep(1200);
    await clickText("^Analyse with evidence check");
    check("analysis (dark) completes", await waitFor("location.pathname==='/analysis' && !!document.querySelector('h1')", 120000), await pathNow());
    await sleep(1800);
    for (const w of WIDTHS) { await viewport(w); await sleep(600); await inspect(`result_${w}`); }
    await viewport(1440);
  }
  if (PHASES.has("dark")) await sweepApp("dark");

  // ================================================================ DARK specifics
  if (PHASES.has("dark")) {
    THEME = "dark";
    const D = (k, v) => { R.probes[k] = v; return v; };
    // --- tooltips: confusion-matrix cell + chart bar
    await viewport(1440); await go("/compare"); await waitFor("!!document.querySelector('.cm__svg')", 25000); await sleep(1200); cur = "dark:tooltips";
    await ev("document.querySelector('.cm__scroll').scrollIntoView({block:'start'})"); await sleep(250);
    const pt = await ev(`(()=>{const s=document.querySelector('.cm__svg'); const r=s.getBoundingClientRect(); const W=Number(s.getAttribute('width')); const cell=(W-240)/36; const k=r.width/W; return {x:r.left+(232+7*cell+cell/2)*k, y:r.top+(214+5*cell+cell/2)*k}})()`);
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: pt.x, y: pt.y }); await sleep(300);
    check("dark: confusion-matrix tooltip appears", await visible(".cm__tip"));
    D("tooltip_matrix", await ev("window.__inspect({root:'.cm__tip'}).contrast")); await shot("dark/tooltip_matrix_1440");
    await ev("document.querySelector('#ev-lab')?.scrollIntoView()"); await sleep(400);
    const bar = await ev("(()=>{const e=[...document.querySelectorAll('.recharts-bar-rectangle')].find(x=>x.getBoundingClientRect().height>2); if(!e) return null; const r=e.getBoundingClientRect(); return {x:r.left+r.width/2,y:r.top+r.height/2}})()");
    if (bar) { await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: bar.x, y: bar.y }); await sleep(500); }
    const tipSel = ".recharts-tooltip-wrapper,.chartfig__tip";
    const tipVisible = await ev(`[...document.querySelectorAll(${JSON.stringify(tipSel)})].some(e=>{const r=e.getBoundingClientRect();return r.width>0&&getComputedStyle(e).visibility!=='hidden'&&e.innerText.trim().length>0})`);
    check("dark: chart-bar tooltip appears on hover", tipVisible);
    if (tipVisible) { D("tooltip_chart", await ev(`window.__inspect({root:'.recharts-tooltip-wrapper'}).contrast`)); await shot("dark/tooltip_chart_1440"); }
    // --- chart axis/legend labels (SVG text) on the whole models page
    D("charts_page_contrast", await ev("window.__inspect().contrast"));
    // --- modal: full-screen matrix
    await ev("document.querySelector('.cm__scroll').scrollIntoView({block:'start'})");
    await clickText("^Full screen", "button");
    check("dark: full-screen matrix dialog opens", await waitFor("!!document.querySelector('.cm__full')", 4000));
    await sleep(600);
    D("modal_fullscreen", await ev("window.__inspect({root:'.cm__full'})")); await shot("dark/modal_fullscreen_1440");
    await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 });
    check("dark: the dialog closes with Escape", await waitFor("!document.querySelector('.cm__full')", 4000));
    // --- dropdowns (native <select>): computed styling and colour scheme
    await go("/history"); await waitFor("!!document.querySelector('.toolbar')"); await sleep(500);
    D("dropdowns", await ev(`[...document.querySelectorAll('select')].map(s=>{const cs=getComputedStyle(s); const o=s.options[0]?getComputedStyle(s.options[0]):null; return {sel:s.className||s.name||'select', scheme:cs.colorScheme, bg:cs.backgroundColor, color:cs.color, optBg:o&&o.backgroundColor, optColor:o&&o.color}})`));
    // --- loading indicator: slow the network, then open a data page and inspect the spinner while it shows
    await go("/about"); await sleep(400);
    await send("Network.emulateNetworkConditions", { offline: false, latency: 2500, downloadThroughput: -1, uploadThroughput: -1 });
    await ev("(()=>{const a=[...document.querySelectorAll('a')].find(x=>x.getAttribute('href')==='/history'); if(a) a.click()})()");
    const spin = await waitFor("!!document.querySelector('.spinner')", 6000);
    check("dark: a loading indicator was captured while data loaded", spin);
    if (spin) { D("spinner", await ev("window.__inspect({root:'.spinner'}).contrast")); await shot("dark/loading_1440"); }
    await send("Network.emulateNetworkConditions", { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 });
    await waitFor("!document.querySelector('.spinner')", 15000);
    // --- real error screen: a stored result that does not exist
    cur = "dark:error-screen"; expectErr = true;
    await go("/history/does-not-exist"); await sleep(1200);
    D("error_page", await ev("window.__inspect().contrast")); await shot("dark/error_history_missing_1440");
    expectErr = false;
    // --- style probes: every status component rendered in the active theme (SYNTHETIC markup, labelled as such)
    await go("/settings"); await waitFor("!!document.querySelector('.switch')");
    D("synthetic_status_components", await ev(`window.__synth(${JSON.stringify(`
      <div class="banner banner--info" role="status"><p>Information banner text</p></div><div class="banner banner--warn"><p>Warning banner text</p></div><div class="banner banner--error" role="alert"><p>Error banner text</p></div>
      <p class="field-error">Field error message</p><span class="badge">Neutral</span> <span class="badge badge--info">Info</span> <span class="badge badge--ok">OK</span> <span class="badge badge--warn">Warn</span> <span class="badge badge--err">Err</span>
      <p class="muted">Muted text</p><small class="muted">Small muted</small><a href="/about">A link</a> <button class="btn">Primary</button> <button class="btn btn--ghost">Ghost</button> <button class="btn btn--danger">Danger</button>
      <div class="card"><h2>Card title</h2><p>Card body text</p><p class="muted">Card muted</p></div><span class="chip">Chip</span><div class="callout"><p>Callout text</p></div>`)})`));
    // --- keyboard focus ring colour/visibility
    D("focus_ring", await ev(`(()=>{const b=document.querySelector('.btn'); b.focus(); const s=getComputedStyle(b); return {outline:s.outlineStyle+' '+s.outlineWidth+' '+s.outlineColor, shadow:s.boxShadow.slice(0,80)}})()`));
  }

  // ================================================================ THEME PERSISTENCE
  if (PHASES.has("theme")) {
    THEME = "dark"; cur = "theme-persistence"; await viewport(1440);
    const attr = () => ev("document.documentElement.getAttribute('data-theme')");
    await go("/settings"); await waitFor("!!document.querySelector('.seg input[value=dark]')");
    check("Settings shows Dark as the selected option", await ev("document.querySelector('.seg input[value=dark]').checked===true"));
    await send("Page.reload"); await sleep(1500); await waitFor("document.readyState==='complete'");
    check("dark theme survives a page refresh (signed in)", (await attr()) === "dark", await attr());
    for (const p of ["/", "/history", "/assistant", "/profile", "/compare", "/about"]) { await go(p); await sleep(400); check(`dark theme persists on a full load of ${p}`, (await attr()) === "dark", await attr()); }
    // client-side navigation (no reload)
    await go("/");
    let ok = true;
    for (const href of ["/history", "/assistant", "/settings", "/profile", "/"]) { await ev(`(()=>{const a=[...document.querySelectorAll('a')].find(x=>x.getAttribute('href')===${JSON.stringify(href)}&&x.getBoundingClientRect().width>0); if(a) a.click()})()`); await sleep(500); if ((await attr()) !== "dark" || (await pathNow()) !== href) { ok = false; R.notes.push(`client nav to ${href}: attr=${await attr()} path=${await pathNow()}`); } }
    check("dark theme persists across client-side navigation", ok);
    // server-side preference is what wins on a fresh browser (cleared storage)
    await ev("localStorage.removeItem('plantify:theme')"); await send("Page.reload"); await sleep(1800);
    check("with cleared browser storage the account preference restores dark after sign-in state loads", await waitFor("document.documentElement.getAttribute('data-theme')==='dark'", 8000), await attr());
    // signed out: theme comes from the browser copy
    await uiSignOutApi(); await go("/login"); await sleep(600);
    check("after sign-out the sign-in screen is still dark (browser copy)", (await attr()) === "dark", await attr());
    await go("/"); await sleep(500);
    check("after sign-out the landing page is still dark", (await attr()) === "dark", await attr());
    // another account with no stored preference, same browser: the previous preference should not leak into its own default... (documented behaviour: browser copy is replaced by account setting at sign-in)
    // sign back in and choose "system" with emulated OS preference
    check("sign back in", await signInUi(EMAIL));
    await go("/settings"); await waitFor("!!document.querySelector('.seg input[value=system]')");
    await click(".seg input[value=system]"); await sleep(500);
    for (const scheme of ["dark", "light"]) {
      await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: scheme }] }); await sleep(500);
      const bg = await ev("getComputedStyle(document.body).backgroundColor");
      const lumOk = await ev(`(()=>{const m=getComputedStyle(document.body).backgroundColor.match(/\\d+/g).map(Number); return (m[0]+m[1]+m[2])/3})()`);
      check(`"Match my device" follows the OS (${scheme})`, (await attr()) === null && (scheme === "dark" ? Number(lumOk) < 60 : Number(lumOk) > 200), `${bg} attr=${await attr()}`);
    }
    await send("Emulation.setEmulatedMedia", { features: [] });
    await click(".seg input[value=light]"); await sleep(500);
    check("choosing Light overrides an OS dark preference", (await attr()) === "light");
    await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] }); await sleep(400);
    check("...and stays light while the OS is dark", (await attr()) === "light" && Number((await ev("getComputedStyle(document.body).backgroundColor.match(/\\d+/g)[0]"))) > 200);
    await send("Emulation.setEmulatedMedia", { features: [] });
    await click(".seg input[value=dark]"); await sleep(500);
    // first-paint flash: record the theme attribute / background on the first animation frames of a fresh load
    await send("Page.addScriptToEvaluateOnNewDocument", { source: `(()=>{window.__frames=[];let n=0;const f=()=>{const r=document.getElementById('root');window.__frames.push({t:Math.round(performance.now()),attr:document.documentElement.getAttribute('data-theme'),bg:document.body?getComputedStyle(document.body).backgroundColor:null,rootKids:r?r.childElementCount:-1});if(++n<40)requestAnimationFrame(f)};requestAnimationFrame(f)})()` });
    await go("/history"); await sleep(1500);
    const frames = await ev("window.__frames||[]");
    const lightFrames = frames.filter((f) => f.attr !== "dark" && f.bg && /^rgb\((2\d\d|1[5-9]\d)/.test(f.bg));
    R.probes.first_paint_frames = frames.slice(0, 12);
    check("no light-coloured frame is painted before the dark theme is applied (flash of wrong theme)", lightFrames.length === 0, `${lightFrames.length} light frame(s) out of ${frames.length}; first: ${JSON.stringify(frames[0])}`);
  }
} catch (e) {
  check("script completed without an exception", false, e && e.stack);
} finally {
  const failed = R.checks.filter((c) => !c.ok);
  const unexpectedConsole = R.console.filter((c) => !c.expected);
  const unexpectedNet = R.network.filter((c) => !c.expected);
  R.summary = { checks: R.checks.length, passed: R.checks.length - failed.length, failed: failed.length, states: R.pages.length, console: R.console.length, unexpectedConsole: unexpectedConsole.length, network: R.network.length, unexpectedNetwork: unexpectedNet.length };
  fs.writeFileSync(path.join(OUT, `release_qa_${TAG}.json`), JSON.stringify(R, null, 1));
  console.log(`\n${R.summary.passed}/${R.summary.checks} checks; ${R.summary.states} page states inspected; console ${R.summary.console} (unexpected ${R.summary.unexpectedConsole}); network>=400 ${R.summary.network} (unexpected ${R.summary.unexpectedNetwork})`);
  try { ws.close(); } catch { /* */ }
  proc.kill();
  process.exit(failed.length ? 1 : 0);
}
