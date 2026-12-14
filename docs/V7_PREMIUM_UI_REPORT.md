# V7 Premium — UI / UX report

Scope: visual and structural redesign of the whole front end, plus the new account screens. **No model, threshold, fusion weight, tier rule, class mapping, dataset or evaluation figure changed**; the prediction pipeline is the one that was already served (SHA-256 check in `V7_FINAL_INTEGRATION_REPORT.md`). Before/after: the pre-premium CSS is preserved in `backups/pre_v7_premium/frontend-react/`; screenshots of the new UI are in `docs/v7_premium_ui/shots/`.

## 1. Design direction

* **Identity**: deep forest green (`#1f4d3a` / `#153627`) with a fresh botanical accent (`#3f9a5f`, `#5cbf7e`), warm off-white page (`#f7f5ef`), white layered cards with a hairline border and a soft two-layer shadow, 16–24 px radii.
* **Typography**: *Fraunces* (variable serif) for headings, hero and big numbers; *Inter* (variable) for text. Both are **self-hosted through npm** (`@fontsource-variable/*`), so the app makes no request to a font CDN.
* **Imagery**: one original, license-free inline-SVG botanical illustration (seedling inside a scan frame over layered hills) on the landing hero and sign-in screens; the crop tiles use the project's own healthy reference photographs (real, served by the backend). No stock photography, no decorative clutter.
* **Icons**: a small inline icon set (`components/Icon.jsx`, 30+ icons, no dependency).
* **Motion**: button/press feedback, switch and cursor transitions, hover on cells; all animation is disabled under `prefers-reduced-motion` (existing rule).
* **Dark theme**: its own colour steps (not an inversion), selectable per account (*Match my device / Light / Dark*), applied immediately and remembered across reloads and devices (stored in the account, mirrored in local storage for the sign-in screens).
* **Colour is never the only signal**: outcomes are text badges ("Confirmed", "Uncertain"…), chart values are available by hover/focus and in text, the confusion-matrix legend names each colour.

## 2. Screens (all redesigned or new)

| Screen | Route | Notes |
|---|---|---|
| Landing | `/` (signed out) | hero, how it works, five outcomes ("never a forced guess"), **coverage from the backend** (14 crops, 36 classes, real reference photos), privacy summary, call to action |
| Register | `/register` | one form: full name, username, email, password, confirm password; live length / match / format hints, field-level server errors (taken username / email), show / hide password; the account exists at once |
| Sign in | `/login` | username or email + password, show / hide password, "Remember me" (off by default, explained), generic error, rate-limit message, session-ended notice |
| Forgot password | `/recover` | honest explanation: no email is sent, the administrator resets it (no fake form) |
| Dashboard | `/` (signed in) | personal figures, 30-day chart, crops, outcomes, recent predictions/conversations, activity timeline, profile completion ring, quick analysis |
| Detect / Camera | `/detect`, `/capture` | same functions, restyled; photo-retention choice shown only when the account allows it |
| Result pages | `/analysis`, `/results` | existing content and numbers unchanged, new surface styling; "Saved to your history" link |
| Models | `/compare` | three labelled evidence sections + the new matrix explorer (see `V7_GRAPH_REDESIGN_REPORT.md`) |
| Assistant | `/assistant` | conversation list (search, new, rename, delete), chat, sources; honest "no language model" note |
| History | `/history`, `/history/:id` | search/filter/sort/paginate, stored-result detail, removal |
| Profile | `/profile` | photo, name, @username, email, member-since date, language, role, location, crops, completion |
| Settings | `/settings` | theme, language, privacy (image retention), contacts, sessions, data export, account deletion |
| Admin | `/admin` | admins only: aggregate figures, masked user list, suspend/reactivate, audit log |
| About | `/about` | extended with the accounts/privacy section |

## 3. Navigation and responsiveness

One navigation definition renders three ways: **≥ 1024 px** a fixed deep-green sidebar with Workspace / Learn groups and the account card; **< 1024 px** a top bar (brand, account menu, menu button with the full list); **< 720 px** additionally a bottom tab bar (Home, Detect, Assistant, History, Profile). Signed-out visitors get a public top bar (Models, About, Sign in, Get started). Every link and button performs a real action (no placeholder controls); tests assert that all main destinations are links.

Responsive evidence (real browser, `premium_qa.mjs`): at **1440, 768 and 390 px** the dashboard, detect, history, assistant, profile, settings and models pages show **no horizontal page scroll**; the menu opens with all destinations; the bottom tab bar is present on the phone; landing, sign-in and registration pages were audited at 390 and 768 px. The confusion matrix scrolls inside its own frame. Touch targets: the audit flagged and fixed the auth logo link and the conversation rename/delete icon buttons (now 40 px); the remaining item below 36 px is the existing heat-map opacity slider (32 px high) — see limitations.

## 4. Forms, states and feedback

* Forms: labelled fields, inline errors (`role="alert"`), disabled submit until valid, password fields use `autocomplete="current-password"` / `"new-password"` so password managers work, with a labelled show / hide toggle (`aria-pressed`), countdowns announced politely.
* Loading: spinners with text on every data page; busy labels on buttons ("Sending…", "Checking…").
* Empty states: dashboard, history ("No saved results yet" vs "No results match your filters"), conversations, crops.
* Error states: network and server errors use the existing banner with *Try again*; rate limiting, expired/invalid code, unavailable delivery channel, session expiry all have specific messages. Verified in Vitest and in the browser run (wrong code shows "That code is not correct", etc.).

## 5. Test evidence

* Vitest: **142 passed** (118 existing, unchanged and passing + 24 new for sign-in, registration, delivery-unavailable, rate limiting, history, detail, settings, theme, assistant conversations, admin guard, navigation, matrix explorer, return-to path).
* Real-browser flow `frontend-react/qa/premium_qa.mjs` — results in `docs/v7_premium_ui/premium_qa_results.json` (counts in `V7_FINAL_INTEGRATION_REPORT.md`).
* Production build: `npm run build` succeeds.

## 6. Files changed

New: `src/Root.jsx`, `src/auth/AuthContext.jsx`, `src/constants.js`, pages `Landing, Auth, Dashboard, MyHistory, Profile, Settings, Admin`, components `AuthParts, Avatar, Botanical, Charts, ConfusionExplorer, Icon, tier`, `src/styles/premium.css`, `src/test/premium.test.jsx`, `qa/premium_qa.mjs`. Modified: `main.jsx`, `App.jsx`, `api/client.js`, `components/Navbar.jsx`, pages `About, Analysis, Assistant, Compare, Detect, History, Home, Results`, `styles/app.css` (design tokens, dark theme, neutral surfaces → tokens). `<App/>` stays renderable without the new auth provider, which is why the 118 earlier tests pass unmodified.

## 7. Known limitations

* The older browser QA suites (`qa/browser_qa*.mjs`, 179 checks in the master pass) were written for the anonymous UI and were **not re-run**: their entry pages now require a session. The premium flow script replaces them for the flows it covers (sign-up, analysis, history, assistant, models, settings, deletion); the pre-existing result-page assertions are covered by the unchanged Vitest suites.
* Language selection is stored, but the interface and guidance text are English only.
* The heat-map opacity slider (existing control) is 32 px high, below the 36 px threshold of the audit.
* Dark mode was reviewed visually on the dashboard only; history, settings and models pages were captured in dark mode (`docs/v7_premium_ui/shots/*_dark_1440.jpg`) but not individually reviewed, and the evidence-result pages inherit the tokens without a dark-mode review.
* Full-page screenshots taken by the QA tool show the fixed sidebar and bottom bar mid-page; that is a capture artefact, not a layout defect.
