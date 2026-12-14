// V7 PREMIUM end-to-end browser QA (headless Edge over the DevTools protocol; Node 22, no extra packages).
// Real backend, real models, real browser. Sign-in is username / e-mail + password (Argon2id); there is no e-mail, no code and no mailbox in this flow.
// Covers: registration -> login -> dashboard -> plant detection -> results -> assistant -> history -> profile -> settings -> change password -> logout -> login again.
//
//   node qa/premium_qa.mjs <abs-out-dir> <abs-repo-root> <base-url>
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const [OUT, ROOT, BASE = "http://localhost:5173"] = process.argv.slice(2);
const EDGE = process.env.EDGE_PATH || "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const PORT = Number(process.env.QA_PORT || 9422);
const IMAGE = path.join(ROOT, "ml/realworld/data/plantseg/ps_03732.jpg");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
fs.mkdirSync(OUT, { recursive: true });
const SHOTS = path.join(OUT, "shots");
fs.mkdirSync(SHOTS, { recursive: true });
const report = { base: BASE, checks: [], consoleErrors: [], audits: [] };
const STAMP = Date.now() % 100000;
const USERNAME = `qa.farmer.${STAMP}`;
const EMAIL = `${USERNAME}@example.com`;
const PW = "Correct-Horse-9-Battery";
const PW2 = "Second-Secret-Pass-42";

const proc = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${PORT}`, "--disable-gpu", "--no-first-run", `--user-data-dir=${path.join(OUT, "profile_premium")}`, "about:blank"], { stdio: "ignore" });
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
const go = async (p) => { await send("Page.navigate", { url: BASE + p }); await sleep(400); await waitFor("document.readyState==='complete'"); await sleep(600); };
const path_ = () => ev("location.pathname+location.search");
const text = () => ev("document.body.innerText");
const check = (name, ok, detail = "") => { report.checks.push({ name, ok: Boolean(ok), detail: String(detail).slice(0, 200) }); console.log(`${ok ? "PASS" : "FAIL"} ${name}${ok ? "" : "  -> " + String(detail).slice(0, 160)}`); return ok; };
const shot = async (name) => {
  const lm = await send("Page.getLayoutMetrics");
  const h = Math.min(Math.ceil(lm.result.cssContentSize?.height || lm.result.contentSize.height), 5000);
  const w = Math.ceil(lm.result.cssContentSize?.width || lm.result.contentSize.width);
  const r = await send("Page.captureScreenshot", { format: "jpeg", quality: 72, captureBeyondViewport: true, clip: { x: 0, y: 0, width: w, height: h, scale: 1 } });
  fs.writeFileSync(path.join(SHOTS, name + ".jpg"), Buffer.from(r.result.data, "base64"));
};
const audit = async (label) => {
  const a = await ev(`(()=>{const de=document.documentElement;
    const wide=[...document.querySelectorAll('body *')].filter(e=>{const r=e.getBoundingClientRect();return r.right>innerWidth+1&&r.width>0&&!e.closest('.table-wrap,.chat,.cm__scroll,.cm__full,pre,.navbar__links')}).slice(0,3).map(e=>e.tagName+'.'+String(e.className).slice(0,30));
    const small=[...document.querySelectorAll('a[href],button,input:not([type=hidden]):not([hidden]),select,textarea,summary,[role=tab]')].filter(e=>{const r=e.getBoundingClientRect(),s=getComputedStyle(e);return r.width>0&&r.height>0&&s.visibility!=='hidden'&&(r.height<36||r.width<36)&&!(e.tagName==='A'&&getComputedStyle(e).display==='inline')&&!e.closest('.switch')&&!(e.type==='checkbox'||e.type==='radio')}).slice(0,5).map(e=>(e.getAttribute('aria-label')||e.innerText||e.tagName).trim().slice(0,24)+' '+Math.round(e.getBoundingClientRect().width)+'x'+Math.round(e.getBoundingClientRect().height));
    const broken=[...document.images].filter(i=>i.complete&&i.naturalWidth===0&&i.getAttribute('src')).map(i=>i.src.slice(-50));
    return {w:innerWidth,overflowX:de.scrollWidth>innerWidth+1,wide,small,broken,h1:document.querySelectorAll('h1').length,title:document.title}})()`);
  report.audits.push({ label, ...a });
  if (a.overflowX || a.broken.length || a.h1 !== 1) console.log(`  audit ${label}: overflow=${a.overflowX} wide=${a.wide} broken=${a.broken} h1=${a.h1}`);
  return a;
};
const setVal = (sel, val) => ev(`(()=>{const el=document.querySelector(${JSON.stringify(sel)}); if(!el) return false; el.focus(); if(el.select) el.select(); document.execCommand('insertText',false,${JSON.stringify(val)}); return true})()`);
const setSelect = (sel, val) => ev(`(()=>{const el=document.querySelector(${JSON.stringify(sel)}); if(!el) return false; const set=Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set; set.call(el,${JSON.stringify(val)}); el.dispatchEvent(new Event('change',{bubbles:true})); return true})()`);
const click = (sel) => ev(`(()=>{const el=document.querySelector(${JSON.stringify(sel)}); if(!el) return false; el.click(); return true})()`);
const clickText = (re, scope = "button,a,[role=tab],summary,label") => ev(`(()=>{const rx=new RegExp(${JSON.stringify(re)},'i'); const el=[...document.querySelectorAll(${JSON.stringify(scope)})].find(e=>{const r=e.getBoundingClientRect();return r.width>0&&rx.test((e.innerText||e.getAttribute('aria-label')||'').trim())}); if(!el) return false; el.click(); return true})()`);
const setValAt = (sel, i, val) => ev(`(()=>{const el=document.querySelectorAll(${JSON.stringify(sel)})[${i}]; if(!el) return false; el.focus(); if(el.select) el.select(); document.execCommand('insertText',false,${JSON.stringify(val)}); return true})()`);
const submitBtn = () => ev("(()=>{const b=document.querySelector('form button[type=submit]'); return b ? {disabled: b.disabled, text: b.innerText.trim()} : null})()");
const fillRegister = async ({ name = "Asha Kumar QA", username = USERNAME, email = EMAIL, password = PW, confirm = password } = {}) => {
  await setVal("input[autocomplete=name]", name);
  await setVal("input[autocomplete=username]", username);
  await setVal("input[type=email]", email);
  await setValAt("input[autocomplete=new-password]", 0, password);
  await setValAt("input[autocomplete=new-password]", 1, confirm);
};
const fillLogin = async (identifier, password) => {
  await setVal("input[autocomplete=username]", identifier);
  await setVal("input[autocomplete=current-password]", password);
};
const signInUi = async (identifier, password) => { await go("/login"); await fillLogin(identifier, password); await clickText("^Sign in$", "button[type=submit]"); };
const fileInput = async (file) => {
  const doc = await send("DOM.getDocument");
  const q = await send("DOM.querySelector", { nodeId: doc.result.root.nodeId, selector: "input[type=file]" });
  await send("DOM.setFileInputFiles", { nodeId: q.result.nodeId, files: [file] });
};
const viewport = (width, height = 900) => send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: width < 800 });
const visible = (sel) => ev(`(()=>{const e=document.querySelector(${JSON.stringify(sel)}); if(!e) return false; const r=e.getBoundingClientRect(),s=getComputedStyle(e); return r.width>0&&r.height>0&&s.display!=='none'&&s.visibility!=='hidden'})()`);

async function signUp(width) {
  await go("/register");
  check(`register page: full name, username, email, password and confirm password only (${width})`, /Create your account/.test(await text()) && (await ev("document.querySelectorAll('form input:not([type=checkbox])').length")) === 5
    && await visible("input[autocomplete=name]") && await visible("input[autocomplete=username]") && await visible("input[type=email]") && (await ev("document.querySelectorAll('input[autocomplete=new-password]').length")) === 2);
  check(`register page has no verification code, stepper, phone or SMS element (${width})`, !(await visible(".stepper")) && !(await visible("input[type=tel]")) && !(await visible("input[autocomplete=one-time-code]")) && !/verification|one-time|resend|mobile|sms|phone|otp/i.test(await text()));
  await shot(`register_form_${width}`);
  check("the create button is disabled while the form is empty", (await submitBtn()).disabled === true);
  await fillRegister({ password: "short", confirm: "short" });
  check("a too-short password keeps the button disabled and says how many characters", (await submitBtn()).disabled === true && /Too short/.test(await text()));
  await fillRegister({ confirm: PW + "x" });
  check("mismatching passwords are flagged and keep the button disabled", (await submitBtn()).disabled === true && /do not match/.test(await text()));
  await fillRegister({ username: "a b" });
  check("an invalid username is flagged before anything is sent", (await submitBtn()).disabled === true && /3-30 characters/.test(await text()));
  await fillRegister();
  check("a valid form enables the button", (await submitBtn()).disabled === false);
  await shot(`register_filled_${width}`);
  await clickText("^Create account", "button[type=submit]");
  check("the account is created and the personal dashboard opens immediately (no code, no verification step)", await waitFor("/Asha/.test(document.body.innerText) && !!document.querySelector('.welcome--personal')", 12000), (await path_()));
}

try {
  // ============================================================== desktop, light
  await viewport(1440, 900);
  await go("/");
  let t = await text();
  check("signed-out visitors see the landing page (not the app)", /Spot plant disease early/.test(t) && !!(await visible(".hero")) && /Create a free account/.test(t));
  check("landing shows real coverage numbers from the backend", /\d+ crops, \d+ crop \/ condition classes/.test(t), t.match(/\d+ crops, \d+[^\n]*/)?.[0]);
  await shot("landing_1440"); await audit("landing_1440");
  await go("/history");
  check("a private page redirects a signed-out visitor to the sign-in screen", (await path_()) === "/login", await path_());
  await shot("login_1440"); await audit("login_1440");
  await go("/compare");
  check("the Models page is public and has the three labelled evidence sections", (await ev("document.querySelectorAll('.evidence').length")) === 3);
  await go("/login");
  check("the sign-in page offers username/email + password, show/hide, remember me and a registration link only", await visible("input[autocomplete=username]") && await visible("input[autocomplete=current-password]") && await visible("button[aria-label='Show password']")
    && /Remember me/.test(await text()) && /Create an account/.test(await text()) && !(await visible("input[type=tel]")) && !/verification|one-time|resend|mobile|sms|phone|otp/i.test(await text()));
  await shot("login_form_1440");
  await fillLogin("nobody.here", PW);
  await clickText("^Sign in$", "button[type=submit]");
  const generic = await waitFor("/Incorrect username\\/email or password/.test(document.body.innerText)", 8000);
  check("an unknown user gets the generic message", generic);

  await signUp(1440);
  await waitFor("/No analyses yet/.test(document.body.innerText)", 10000);
  t = await text();
  check("dashboard greets the user by name and starts empty (no fake data)", /Good (morning|afternoon|evening), Asha/.test(t) && /No analyses yet/.test(t) && /Analyses\s*\n?\s*0/i.test(t), t.slice(0, 200));
  await shot("dashboard_empty_1440"); await audit("dashboard_empty_1440");
  await fileInput(IMAGE);
  check("Quick analysis on the dashboard hands the chosen photograph to the Detect page", await waitFor("location.pathname==='/detect' && !!document.querySelector('img[alt=\"Selected leaf preview\"]')", 10000), await path_());
  await go("/capture");
  check("the Camera page opens with the camera source selected and a clear fallback to upload", /Capture a leaf photo/.test(await text()) && (await ev("document.querySelector('.tab.is-active')?.innerText")) === "Use the camera");
  await shot("camera_1440"); await audit("camera_1440");

  // ---------------------------------------------------------- analysis -> history
  await go("/detect");
  await fileInput(IMAGE);
  await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 8000);
  await sleep(1200);
  await shot("detect_with_photo_1440");
  const keepVisible = /Keep this photograph/.test(await text());
  check("photo retention is not offered while the account setting is off", !keepVisible && /photograph itself is not kept/.test(await text()));
  await clickText("^Analyse with evidence check");
  check("analysis completes and the evidence-checked result opens", await waitFor("location.pathname==='/analysis' && !!document.querySelector('h1')", 90000), await path_());
  await sleep(1500);
  await shot("result_1440"); await audit("result_1440");
  await go("/history");
  check("the analysis was saved to the user's own history", await waitFor("document.querySelectorAll('table tbody tr').length===1", 8000) && /not kept/.test(await text()), (await text()).slice(0, 300));
  await shot("history_1440"); await audit("history_1440");
  await setVal(".toolbar__search input", "zzzz-no-match");
  check("searching shows a distinct empty state", await waitFor("/No results match your filters/.test(document.body.innerText)", 5000));
  await shot("history_no_match_1440");
  await setVal(".toolbar__search input", "");
  await clickText("^Reset filters");
  await waitFor("document.querySelectorAll('table tbody tr').length===1", 5000);
  await clickText("^Open$");
  check("a stored result opens with its tier, confidence, model scores and the 'no photograph stored' notice", await waitFor("/No photograph stored/.test(document.body.innerText) && /Individual model scores/.test(document.body.innerText)", 8000));
  await shot("history_detail_1440"); await audit("history_detail_1440");

  // ---------------------------------------------------------- settings, image retention, profile
  await go("/settings");
  await waitFor("!!document.querySelector('.switch')");
  await shot("settings_1440"); await audit("settings_1440");
  await click(".switch input[type=checkbox]");
  check("turning on image retention is saved by the server", await waitFor("document.querySelector('.switch input').checked===true", 5000));
  await go("/detect");
  await waitFor("!!document.querySelector('input[type=file]')");
  await fileInput(IMAGE);
  await waitFor("!!document.querySelector('img[alt=\"Selected leaf preview\"]')", 8000);
  check("with retention on, keeping the photograph is an explicit per-analysis choice", /Keep this photograph with the saved result/.test(await text()));
  await go("/profile");
  await waitFor("!!document.querySelector('.profile__form')");
  await setVal(".profile__form input[maxlength='80']", "India");
  await clickText("^Tomato$", ".chip");
  await clickText("^Save changes");
  check("profile edits are saved", await waitFor("/Saved/.test(document.body.innerText)", 6000));
  await fileInput(IMAGE);
  check("a profile photo can be uploaded", await waitFor("!!document.querySelector('.profile__photo .avatar-pic img')", 8000));
  await shot("profile_1440"); await audit("profile_1440");
  await go("/");
  check("the profile photo and completion are reflected on the dashboard", await waitFor("!!document.querySelector('.navbar__account .avatar-pic img')", 6000));
  await shot("dashboard_1440"); await audit("dashboard_1440");

  // ---------------------------------------------------------- assistant conversations
  await go("/assistant");
  await waitFor("!!document.querySelector('.convs')");
  await setVal("input[aria-label='Your question']", "What are the symptoms of tomato late blight?");
  await clickText("^Ask$");
  check("the assistant answers from the knowledge base with sources", await waitFor("!!document.querySelector('.msg--bot .sources')", 20000));
  check("the conversation is saved and listed", await waitFor("document.querySelectorAll('.convs li').length>=1", 6000));
  await shot("assistant_1440"); await audit("assistant_1440");
  await go("/assistant");
  await waitFor("document.querySelectorAll('.convs__open').length>=1");
  await click(".convs__open");
  check("an earlier conversation can be reopened after a reload", await waitFor("document.querySelectorAll('.msg--bot').length>=1", 6000));
  await click(".convs__tools button[aria-label^='Rename']");
  await ev("(()=>{const i=document.querySelector('.convs form input'); i.focus(); i.select(); document.execCommand('insertText',false,'Blight notes'); i.form.requestSubmit();})()");
  check("a conversation can be renamed", await waitFor("/Blight notes/.test(document.querySelector('.convs').innerText)", 5000));

  // ---------------------------------------------------------- models page: one matrix at a time
  await go("/compare");
  await waitFor("!!document.querySelector('.cm__svg')", 20000);
  await sleep(600);
  check("the confusion matrix shows ONE model at a time with a selector for all three", (await ev("document.querySelectorAll('.cm .seg [role=tab]').length")) === 3 && (await ev("document.querySelectorAll('.cm__svg').length")) === 1);
  check("axis titles and legend are present", /Actual disease/.test(await ev("document.querySelector('.cm__svg').textContent")) && /Predicted disease/.test(await ev("document.querySelector('.cm__svg').textContent")) && (await ev("document.querySelectorAll('.cm__legend li').length")) === 3);
  await sleep(2500);
  const bars = await ev("[...document.querySelectorAll('.recharts-bar-rectangle path, .recharts-bar-rectangle rect')].map(e=>e.getBoundingClientRect().height).filter(h=>h>2).length");
  check("the metric bar charts actually draw their bars (not blank)", bars >= 6, bars);
  await ev("document.querySelector('#ev-lab').scrollIntoView()");
  const hover = async (i, j) => {
    await ev("document.querySelector('.cm__scroll').scrollIntoView({block:'start'})");
    await sleep(200);
    const p = await ev(`(()=>{const s=document.querySelector('.cm__svg'); const r=s.getBoundingClientRect(); const W=Number(s.getAttribute('width')); const cell=(W-240)/36; const k=r.width/W; return {x:r.left+(232+${j}*cell+cell/2)*k, y:r.top+(214+${i}*cell+cell/2)*k}})()`);
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: p.x, y: p.y });
    await sleep(200);
    return ev("document.querySelector('.cm__tip')?.innerText||''");
  };
  const tip = await hover(5, 7);
  check("hovering a cell shows actual / predicted class names and the count", /Cercospora/.test(tip) && /Northern Leaf Blight/.test(tip) && /Mistake: 7/.test(tip), tip);
  const tip2 = await hover(0, 0);
  check("a diagonal cell is described as correct", /Correct: \d+ of \d+/.test(tip2), tip2);
  await shot("compare_vit_1440"); await audit("compare_vit_1440");
  const mist = await ev("document.querySelectorAll('.mixups li').length");
  check("exactly three top mix-ups are shown first, the rest in an expandable list", mist === 3 && !!(await visible(".cm__more")), mist);
  await click(".cm__more summary");
  check("the remaining mistakes expand", (await ev("document.querySelectorAll('.cm__list li').length")) > 0);
  for (const [label, re] of [["MobileNetV2", "^MobileNetV2$"], ["Custom CNN", "^Custom CNN \\(archived\\)$"]]) {
    await clickText(re, "[role=tab]");
    await waitFor(`/${label}/.test(document.querySelector('.cm__summary')?.innerText||'')`, 8000);
    check(`selector switches to ${label}`, /laboratory test images/.test(await ev("document.querySelector('.cm__summary')?.innerText||''")));
    await shot(`compare_${label.replace(/\W/g, "").toLowerCase()}_1440`);
  }
  await clickText("^Full screen", "button");
  check("full-screen view opens and closes (Escape)", await waitFor("!!document.querySelector('.cm__full')", 4000));
  await shot("compare_fullscreen_1440");
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 });
  check("Escape closes full screen", await waitFor("!document.querySelector('.cm__full')", 4000));
  check("the three evidence kinds are separate sections, and laboratory results are labelled as such", /Laboratory test split/.test(await text()) && /do not measure accuracy on field photographs/.test(await text()));
  await shot("compare_page_1440");

  // ---------------------------------------------------------- dark theme
  await go("/settings");
  await waitFor("!!document.querySelector('.seg input[value=dark]')");
  await click(".seg input[value=dark]");
  check("choosing Dark applies the dark theme and persists it", await waitFor("document.documentElement.getAttribute('data-theme')==='dark'", 5000));
  await shot("settings_dark_1440");
  await go("/");
  check("the dark theme survives a reload", (await ev("document.documentElement.getAttribute('data-theme')")) === "dark");
  await shot("dashboard_dark_1440"); await audit("dashboard_dark_1440");
  await go("/compare");
  await waitFor("!!document.querySelector('.cm__svg')", 20000); await sleep(600);
  await shot("compare_dark_1440");
  await go("/history"); await sleep(800); await shot("history_dark_1440");
  await go("/settings"); await waitFor("!!document.querySelector('.seg input[value=light]')"); await click(".seg input[value=light]"); await sleep(600);

  // ---------------------------------------------------------- profile, settings, change password, logout, login again
  await go("/profile");
  check("the profile shows the name, @username, email and member-since date, and no phone number", await waitFor(`document.body.innerText.includes(${JSON.stringify("@" + USERNAME)}) && document.body.innerText.includes(${JSON.stringify(EMAIL)}) && /Member since/.test(document.body.innerText) && !/mobile|sms|phone number/i.test(document.body.innerText)`, 8000));
  await go("/settings");
  check("settings has username / email, change password and delete sections and no contact / OTP element", await waitFor("/Username and email/.test(document.body.innerText) && /Change password/.test(document.body.innerText) && /Delete my account/.test(document.body.innerText)", 8000) && !/Verified contacts|mobile number|verification code/i.test(await text()));
  await shot("settings_1440");
  const pwCard = "(()=>[...document.querySelectorAll('section.card')].find(x=>/Change password/.test(x.querySelector('h2')?.innerText||'')))()";
  const typeInCard = (i, v) => ev(`(()=>{const el=${pwCard}.querySelectorAll('input')[${i}]; el.focus(); el.select(); document.execCommand('insertText',false,${JSON.stringify(v)}); return true})()`);
  await typeInCard(0, "wrong-password-1"); await typeInCard(1, PW2); await typeInCard(2, PW2);
  await sleep(300);
  await ev(`(()=>{${pwCard}.querySelector('button[type=submit]').click(); return true})()`);
  check("a wrong current password is refused on that field and nothing changes", await waitFor("/current password is not correct/i.test(document.body.innerText)", 8000));
  // now the right one
  await typeInCard(0, PW); await typeInCard(1, PW2); await typeInCard(2, PW2);
  await sleep(300);
  await ev(`(()=>{${pwCard}.querySelector('button[type=submit]').click(); return true})()`);
  check("the password is changed (status message) and the form is emptied", await waitFor("/Password changed/.test(document.body.innerText)", 8000) && (await ev(`(()=>[...${pwCard}.querySelectorAll('input')].every((i)=>i.value===''))()`)));
  check("this browser stays signed in after the change", (await ev("(async()=>{const j=await (await fetch('/api/auth/me')).json();return j.data.authenticated})()")) === true);
  await shot("password_changed_1440");
  await ev("document.querySelector('.navbar__account-actions button[aria-label=\"Sign out\"]').click()");
  check("logout returns to the public landing page", await waitFor("location.pathname==='/' && !!document.querySelector('.hero')", 8000));
  await go("/dashboard");
  check("after logout private pages are closed again", (await path_()) === "/login");
  await go("/about"); await go("/login");
  await fillLogin(USERNAME, PW);
  await clickText("^Sign in$", "button[type=submit]");
  check("the OLD password no longer works (generic message, still on the form)", await waitFor("/Incorrect username\\/email or password/.test(document.body.innerText)", 8000) && (await path_()) === "/login");
  check("the failed attempt emptied the password field", (await ev("document.querySelector('input[autocomplete=current-password]').value")) === "");
  await fillLogin(USERNAME.toUpperCase(), PW2);
  check("show / hide password toggles the field", (await click("button[aria-label='Show password']")) && (await ev("document.querySelector('input[autocomplete=current-password]').type")) === "text" && (await click("button[aria-label='Hide password']")) && (await ev("document.querySelector('input[autocomplete=current-password]').type")) === "password");
  await click("input[type=checkbox]");                                                                    // remember me
  await clickText("^Sign in$", "button[type=submit]");
  check("login again with the NEW password (username in capitals) shows the same account and its history", await waitFor("!!document.querySelector('.welcome--personal') && /Asha/.test(document.body.innerText)", 15000) && (await ev("(async()=>{const r=await fetch('/api/me/predictions');const j=await r.json();return j.data.total})()")) === 1);
  check("'Remember me' created a persistent session", (await ev("(async()=>{const j=await (await fetch('/api/auth/me')).json();return j.data.session.persistent})()")) === true);

  // sign in with the e-mail address as well
  await ev("document.querySelector('.navbar__account-actions button[aria-label=\"Sign out\"]').click()");
  await waitFor("!!document.querySelector('.hero')", 8000);
  await signInUi(EMAIL, PW2);
  check("the e-mail address works as the identifier too", await waitFor("!!document.querySelector('.welcome--personal')", 15000));

  // ---------------------------------------------------------- tablet and phone
  for (const [w, label] of [[768, "tablet"], [390, "phone"]]) {
    await viewport(w, w < 800 ? 844 : 1000);
    for (const [p, n] of [["/", "dashboard"], ["/detect", "detect"], ["/history", "history"], ["/assistant", "assistant"], ["/profile", "profile"], ["/settings", "settings"], ["/compare", "compare"]]) {
      await go(p);
      if (n === "compare") { await waitFor("!!document.querySelector('.cm__svg')", 20000); await sleep(500); }
      await sleep(500);
      const a = await audit(`${n}_${w}`);
      await shot(`${n}_${w}`);
      check(`${label} ${n}: no horizontal page scroll`, !a.overflowX, a.wide);
    }
    await go("/");
    check(`${label}: navigation is reachable (${w < 720 ? "bottom tab bar" : "menu button"})`, w < 720 ? await visible(".tabbar") : await visible(".navbar__toggle"));
    await click(".navbar__toggle");
    await sleep(300);
    check(`${label}: the menu opens with every destination`, (await ev("document.querySelectorAll('.navbar__links.is-open a').length")) >= 7);
    await shot(`menu_open_${w}`);
  }
  // public pages on a phone
  await ev("fetch('/api/auth/logout',{method:'POST',credentials:'include',headers:{'X-CSRF-Token':(window.__csrf||'')}}).catch(()=>{})");
  await viewport(390, 844);
  await go("/profile"); await click(".navbar__toggle");
  await ev("(async()=>{const me=await (await fetch('/api/auth/me')).json(); await fetch('/api/auth/logout',{method:'POST',headers:{'X-CSRF-Token':me.data.csrf_token}})})()");
  await go("/"); await shot("landing_390"); await audit("landing_390");
  await go("/login"); await shot("login_390"); await audit("login_390");
  await go("/register"); await shot("register_390"); await audit("register_390");
  await viewport(768, 1000); await go("/"); await shot("landing_768"); await go("/login"); await shot("login_768");

  // ---------------------------------------------------------- brute-force limit, duplicate username, recovery page, account deletion
  await viewport(1440, 900);
  await ev("(async()=>{const me=await (await fetch('/api/auth/me')).json(); if(me.data.authenticated){await fetch('/api/auth/logout',{method:'POST',headers:{'X-CSRF-Token':me.data.csrf_token}})}})()");
  await go("/login");
  let limited = false;
  for (let i = 0; i < 10 && !limited; i++) {
    await fillLogin("rate.limit.probe", `wrong-password-${i}`);
    await clickText("^Sign in$", "button[type=submit]");
    await sleep(500);
    limited = await waitFor("/Too many attempts/.test(document.body.innerText)", 1500);
  }
  check("repeated failed sign-ins are rate-limited in the UI ('Too many attempts')", limited);
  await shot("login_rate_limited_1440");
  await go("/register");
  await fillRegister({ name: "Duplicate Person", email: `other.${STAMP}@example.com` });
  await clickText("^Create account", "button[type=submit]");
  check("registering an existing username is refused next to the username field", await waitFor("/already taken/.test(document.body.innerText) && document.querySelector('input[autocomplete=username]').getAttribute('aria-invalid')==='true'", 8000));
  check("...and what was typed is kept", (await ev("document.querySelector('input[autocomplete=name]').value")) === "Duplicate Person");
  await go("/register");
  await fillRegister({ name: "Duplicate Person", username: `dup.${STAMP}` });
  await clickText("^Create account", "button[type=submit]");
  check("registering an existing email address is refused next to the email field", await waitFor("/already exists/.test(document.body.innerText) && document.querySelector('input[type=email]').getAttribute('aria-invalid')==='true'", 8000));
  await go("/recover");
  check("the forgotten-password page explains that the administrator resets it (no fake reset form)", /Ask the administrator/.test(await text()) && !(await visible("form")) && !(await visible("input")) && !/mobile|sms|phone|verification|one-time/i.test(await text()));
  await shot("recover_1440");
  await signInUi(USERNAME, PW2);
  await waitFor("!!document.querySelector('.welcome--personal')", 15000);
  await go("/settings");
  await waitFor("!!document.querySelector('.card--danger')");
  await shot("settings_danger_1440");
  await setVal(".card--danger input[autocomplete=off]", "DELETE");
  await setVal(".card--danger input[autocomplete=current-password]", "wrong-password-1");
  await clickText("^Delete my account permanently", "button[type=submit]");
  check("deleting with a wrong password is refused and the account survives", await waitFor("/current password is not correct/i.test(document.body.innerText)", 8000) && (await ev("(async()=>{const j=await (await fetch('/api/auth/me')).json();return j.data.authenticated})()")) === true);
  await setVal(".card--danger input[autocomplete=current-password]", PW2);
  await clickText("^Delete my account permanently", "button[type=submit]");
  check("after confirming with the password the account is deleted and the user is signed out", await waitFor("location.pathname==='/' && !!document.querySelector('.hero')", 10000));
  await signInUi(USERNAME, PW2);
  check("a deleted account can no longer sign in (generic message)", await waitFor("/Incorrect username\\/email or password/.test(document.body.innerText)", 8000));
} catch (e) {
  check("script completed without an exception", false, e && e.stack);
} finally {
  const failed = report.checks.filter((c) => !c.ok);
  report.summary = { checks: report.checks.length, passed: report.checks.length - failed.length, failed: failed.length, consoleErrors: report.consoleErrors.length };
  fs.writeFileSync(path.join(OUT, "premium_qa_results.json"), JSON.stringify(report, null, 1));
  console.log(`\n${report.summary.passed}/${report.summary.checks} checks passed; ${report.consoleErrors.length} console/server errors`);
  report.consoleErrors.slice(0, 12).forEach((e) => console.log("  !", e));
  try { ws.close(); } catch { /* */ }
  proc.kill();
  process.exit(failed.length ? 1 : 0);
}
