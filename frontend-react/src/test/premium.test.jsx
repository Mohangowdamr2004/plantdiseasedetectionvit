import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Root from "../Root.jsx";
import { AuthProvider } from "../auth/AuthContext.jsx";
import { AUTH_LOST_EVENT, api, setCsrfToken } from "../api/client.js";
import ConfusionExplorer, { prettyClass } from "../components/ConfusionExplorer.jsx";

const reply = (body, status = 200) => Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body) });
const okData = (data, status = 200) => reply({ success: true, data }, status);
const fail = (code, message, status = 400, details) => reply({ success: false, error: { code, message, ...(details ? { details } : {}) } }, status);

// A tiny router for fetch: the first matching [method, url-substring] wins; unmatched calls fail loudly so a test never silently depends on an unexpected request.
function mockFetch(routes) {
  const calls = [];
  const f = vi.fn((url, init = {}) => {
    const method = (init.method || "GET").toUpperCase();
    calls.push({ url: String(url), method, init });
    const path = String(url).split("?")[0];
    const hit = (frag) => path === frag || path.startsWith(`${frag}/`) || (frag.endsWith("/") && path.startsWith(frag));
    for (const [m, frag, handler] of routes) if (m === method && hit(frag)) return typeof handler === "function" ? handler(init, String(url)) : handler;
    return fail("unmocked", `unmocked ${method} ${url}`, 500);
  });
  vi.stubGlobal("fetch", f);
  f.calls = calls;
  return f;
}

const USER = {
  id: "u1", full_name: "Asha Kumar", role: "user", status: "active", created_at: 1700000000, username: "asha", email: "asha@example.com", has_password: true,
  profile: { language: "en", country: null, state: null, district: null, farming_role: null, farming_role_label: null, preferred_crops: [], has_photo: false },
  preferences: { theme: "system", notifications: false, retain_images: false, language: "en" },
  profile_completion: { percent: 38, done: 3, total: 8, missing: ["Farming role", "Country", "State / region", "Preferred crops", "Profile photo"] },
};
const ME_ANON = ["GET", "/api/auth/me", () => okData({ authenticated: false })];
const ME_USER = ["GET", "/api/auth/me", () => okData({ authenticated: true, user: USER, csrf_token: "csrf-1", session: { expires_at: 9999999999, idle_expires_at: 9999999999, method: "email" } })];
const renderRoot = (path) => render(<MemoryRouter initialEntries={[path]}><AuthProvider><Root /></AuthProvider></MemoryRouter>);

beforeEach(() => { vi.restoreAllMocks(); setCsrfToken(null); document.documentElement.removeAttribute("data-theme"); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("api client: sessions and CSRF", () => {
  it("sends credentials always and the CSRF token on state-changing requests only", async () => {
    const f = mockFetch([["GET", "/api/health", okData({})], ["POST", "/api/auth/logout", okData({})]]);
    setCsrfToken("tok-123");
    await api.health();
    await api.auth.logout();
    expect(f.calls[0].init.credentials).toBe("include");
    expect(f.calls[0].init.headers["X-CSRF-Token"]).toBeUndefined();
    expect(f.calls[1].init.headers["X-CSRF-Token"]).toBe("tok-123");
  });

  it("announces a lost session when the server answers not_authenticated", async () => {
    mockFetch([["GET", "/api/me/dashboard", fail("not_authenticated", "Sign in to continue.", 401)]]);
    const seen = vi.fn();
    window.addEventListener(AUTH_LOST_EVENT, seen);
    await expect(api.me.dashboard()).rejects.toMatchObject({ code: "not_authenticated", status: 401 });
    window.removeEventListener(AUTH_LOST_EVENT, seen);
    expect(seen).toHaveBeenCalledTimes(1);
  });
});

describe("signed-out experience", () => {
  it("shows the public landing page with real coverage numbers", async () => {
    mockFetch([ME_ANON, ["GET", "/api/coverage", okData({ crops: [{ crop: "Tomato", conditions: ["Late blight"], has_healthy_class: true }], n_crops: 14, n_classes: 36 })], ["GET", "/api/reference/healthy", okData({ crops: [] })]]);
    renderRoot("/");
    expect(await screen.findByRole("heading", { level: 1, name: /Spot plant disease early/ })).toBeInTheDocument();
    expect(await screen.findByText("14 crops, 36 crop / condition classes")).toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: "Create a free account" })[0]).toHaveAttribute("href", "/register");
  });

  it("sends a visitor who asks for a private page to the sign-in screen", async () => {
    mockFetch([ME_ANON]);
    renderRoot("/history");
    expect(await screen.findByRole("heading", { name: "Welcome back" })).toBeInTheDocument();
  });
});

const DASHBOARD = ["GET", "/api/me/dashboard", () => okData({ total_analyses: 0, analyses_last_30_days: 0, by_tier: {}, frequent_crops: [], recent_predictions: [], daily_counts: [], conversation_count: 0, recent_conversations: [], average_processing_ms: null, profile_completion: USER.profile_completion, activity: [] })];

const fillLogin = (identifier, password) => {
  fireEvent.change(screen.getByLabelText("Username or email"), { target: { value: identifier } });
  fireEvent.change(screen.getByLabelText("Password"), { target: { value: password } });
};
const PW = "Correct-Horse-9-Battery";

describe("sign-in with username or email and a password", () => {
  it("signs in with a username, sends exactly the typed credentials and lands on the dashboard", async () => {
    const f = mockFetch([ME_ANON, ["POST", "/api/auth/login", okData({ authenticated: true, user: USER, csrf_token: "csrf-9" })], DASHBOARD, ["GET", "/api/health", okData({})]]);
    renderRoot("/login");
    await screen.findByRole("heading", { name: "Welcome back" });
    expect(screen.getByRole("button", { name: "Sign in" })).toBeDisabled();                                   // nothing typed yet
    fillLogin("  asha ", PW);
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("heading", { level: 1, name: /Asha\./ })).toBeInTheDocument();
    expect(JSON.parse(f.calls.find((c) => c.url.endsWith("/api/auth/login")).init.body)).toEqual({ identifier: "asha", password: PW, remember: false });
  });

  it("a wrong password shows the generic message, keeps the user on the form and empties the password field", async () => {
    mockFetch([ME_ANON, ["POST", "/api/auth/login", fail("invalid_credentials", "Incorrect username/email or password.", 401)]]);
    renderRoot("/login");
    await screen.findByLabelText("Username or email");
    fillLogin("asha@example.com", "wrong-password-1");
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Incorrect username/email or password.");
    expect(screen.getByLabelText("Password")).toHaveValue("");
    expect(screen.getByLabelText("Username or email")).toHaveValue("asha@example.com");
  });

  it("shows / hides the password and offers 'Remember me', which is sent only when ticked", async () => {
    const f = mockFetch([ME_ANON, ["POST", "/api/auth/login", okData({ authenticated: true, user: USER, csrf_token: "c" })], DASHBOARD, ["GET", "/api/health", okData({})]]);
    renderRoot("/login");
    const pw = await screen.findByLabelText("Password");
    expect(pw).toHaveAttribute("type", "password");
    fireEvent.click(screen.getByRole("button", { name: "Show password" }));
    expect(screen.getByLabelText("Password")).toHaveAttribute("type", "text");
    expect(screen.getByRole("button", { name: "Hide password" })).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(screen.getByRole("button", { name: "Hide password" }));
    expect(screen.getByLabelText("Password")).toHaveAttribute("type", "password");
    fireEvent.click(screen.getByRole("checkbox", { name: /Remember me on this device/ }));
    fillLogin("asha", PW);
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    await screen.findByRole("heading", { level: 1, name: /Asha\./ });
    expect(JSON.parse(f.calls.find((c) => c.url.endsWith("/api/auth/login")).init.body).remember).toBe(true);
  });

  it("surfaces rate limiting from the server", async () => {
    mockFetch([ME_ANON, ["POST", "/api/auth/login", fail("rate_limited", "Too many attempts. Please wait before trying again.", 429, { retry_after: 600 })]]);
    renderRoot("/login");
    await screen.findByLabelText("Username or email");
    fillLogin("asha", PW);
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/Too many attempts.*10 min/);
  });

  it("has no one-time-code, email-verification, phone or SMS element anywhere on the sign-in, registration or recovery screens", async () => {
    for (const path of ["/login", "/register", "/recover"]) {
      mockFetch([ME_ANON]);
      const { unmount } = renderRoot(path);
      await screen.findByRole("heading", { level: 1 });
      expect(screen.queryByText(/one-time|verification code|verify your|resend|OTP|SMS|mobile|phone|text message|country code/i)).toBeNull();
      expect(screen.queryByLabelText(/verification code/i)).toBeNull();
      expect(document.querySelector("input[type=tel], input[autocomplete=one-time-code], .otp")).toBeNull();
      unmount();
    }
  });

  it("links to registration and to the (honest) forgotten-password page", async () => {
    mockFetch([ME_ANON]);
    renderRoot("/login");
    expect(await screen.findByRole("link", { name: "Create an account" })).toHaveAttribute("href", "/register");
    expect(screen.getByRole("link", { name: "Forgot your password?" })).toHaveAttribute("href", "/recover");
  });

  it("the forgotten-password page says plainly that the administrator must reset it and offers no fake reset form", async () => {
    mockFetch([ME_ANON]);
    renderRoot("/recover");
    expect(await screen.findByRole("heading", { name: "Forgot your password?" })).toBeInTheDocument();
    expect(screen.getByText(/Ask the administrator/)).toBeInTheDocument();
    expect(screen.getByText(/no email or messaging system/)).toBeInTheDocument();
    expect(document.querySelector("form, input")).toBeNull();
  });
});

describe("registration", () => {
  const fillRegister = (over = {}) => {
    const v = { "Full name": "Asha Kumar", Username: "asha", "Email address": "asha@example.com", Password: PW, "Confirm password": PW, ...over };
    for (const [label, value] of Object.entries(v)) fireEvent.change(screen.getByLabelText(label), { target: { value } });
  };

  it("five fields, then the account exists and the user is signed in: no code, no verification step", async () => {
    const f = mockFetch([ME_ANON, ["POST", "/api/auth/register", okData({ authenticated: true, user: USER, csrf_token: "c" }, 201)], DASHBOARD, ["GET", "/api/health", okData({})]]);
    renderRoot("/register");
    const create = await screen.findByRole("button", { name: "Create account" });
    expect(create).toBeDisabled();
    for (const l of ["Full name", "Username", "Email address", "Password", "Confirm password"]) expect(screen.getByLabelText(l)).toBeInTheDocument();
    fillRegister();
    expect(create).toBeEnabled();
    fireEvent.click(create);
    expect(await screen.findByRole("heading", { level: 1, name: /Asha\./ })).toBeInTheDocument();
    expect(JSON.parse(f.calls.find((c) => c.url.endsWith("/api/auth/register")).init.body)).toEqual({ full_name: "Asha Kumar", username: "asha", email: "asha@example.com", password: PW, confirm_password: PW });
    expect(f.calls.some((c) => /verify|\/start|complete|methods/.test(c.url))).toBe(false);
  });

  it("validates before sending: short password, mismatch, bad username and bad email each keep the button disabled and say why", async () => {
    const f = mockFetch([ME_ANON]);
    renderRoot("/register");
    const create = await screen.findByRole("button", { name: "Create account" });
    fillRegister({ Password: "short", "Confirm password": "short" });
    expect(create).toBeDisabled();
    expect(screen.getByText(/Too short \(5 characters\); use at least 10/)).toBeInTheDocument();
    fillRegister({ "Confirm password": PW + "x" });
    expect(create).toBeDisabled();
    expect(screen.getByText("The two passwords do not match.")).toBeInTheDocument();
    fillRegister({ "Confirm password": PW, Username: "a b" });
    expect(create).toBeDisabled();
    expect(screen.getByText(/3-30 characters: letters, digits/)).toBeInTheDocument();
    fillRegister({ Username: "asha", "Email address": "nope" });
    expect(create).toBeDisabled();
    expect(screen.getByText("Enter a valid email address.")).toBeInTheDocument();
    expect(f.calls.some((c) => c.url.endsWith("/api/auth/register"))).toBe(false);
  });

  it("shows a taken username or email next to the field the server names, and keeps what was typed", async () => {
    mockFetch([ME_ANON, ["POST", "/api/auth/register", fail("username_taken", "That username is already taken.", 409, { field: "username" })]]);
    renderRoot("/register");
    await screen.findByRole("button", { name: "Create account" });
    fillRegister();
    fireEvent.click(screen.getByRole("button", { name: "Create account" }));
    expect(await screen.findByText("That username is already taken.")).toBeInTheDocument();
    expect(screen.getByLabelText("Username")).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByLabelText("Username")).toHaveValue("asha");
    expect(screen.getByLabelText("Full name")).toHaveValue("Asha Kumar");
  });

  it("links to sign-in and shows the privacy notice and the hashing statement", async () => {
    mockFetch([ME_ANON]);
    renderRoot("/register");
    expect(await screen.findByRole("link", { name: "Sign in" })).toHaveAttribute("href", "/login");
    expect(screen.getByText(/stored only as a salted Argon2id hash/)).toBeInTheDocument();
  });
});

describe("signed-in pages", () => {
  const withUser = (extra = []) => mockFetch([ME_USER, ...extra]);

  it("dashboard figures come from the server's response, and an empty account shows empty states", async () => {
    withUser([["GET", "/api/me/dashboard", okData({ total_analyses: 0, analyses_last_30_days: 0, by_tier: {}, frequent_crops: [], recent_predictions: [], daily_counts: [], conversation_count: 0,
      recent_conversations: [], average_processing_ms: null, profile_completion: USER.profile_completion, activity: [{ id: 1, event: "registration", label: "Account created", at: 1700000000, details: {} }] })], ["GET", "/api/health", okData({})]]);
    renderRoot("/");
    expect(await screen.findByText(/No analyses yet/)).toBeInTheDocument();
    expect(screen.getByText("Account created")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "38% complete" })).toBeInTheDocument();
    expect(screen.getByText("Your most frequently analysed crops will appear here.")).toBeInTheDocument();
  });

  it("history lists the user's results, filters through the server, and removes an entry after confirmation", async () => {
    const item = { id: "p1", created_at: 1700000000, crop: "Tomato", disease: "Late blight", raw_label: "Tomato___Late_blight", is_healthy: false, status: "CONFIRMED", tier: "CONFIRMED", fused_confidence: 0.973,
      processing_ms: 312, filename: "leaf.jpg", image_retained: false, model_scores: [] };
    const f = withUser([["GET", "/api/me/predictions", okData({ items: [item], total: 1, page: 1, per_page: 10, pages: 1, crops: ["Tomato"] })], ["DELETE", "/api/me/predictions/p1", okData({ deleted: 1 })]]);
    vi.stubGlobal("confirm", vi.fn(() => true));
    renderRoot("/history");
    expect(await screen.findByText("Late blight")).toBeInTheDocument();
    expect(screen.getByText("97.3%")).toBeInTheDocument();
    expect(screen.getByText("312 ms")).toBeInTheDocument();
    expect(screen.getByText("not kept")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Filter by outcome"), { target: { value: "UNCERTAIN" } });
    await waitFor(() => expect(f.calls.some((c) => c.url.includes("tier=UNCERTAIN"))).toBe(true));
    fireEvent.click(screen.getAllByRole("button", { name: /Remove Late blight/ })[0]);
    await waitFor(() => expect(f.calls.some((c) => c.method === "DELETE" && c.url.endsWith("/api/me/predictions/p1"))).toBe(true));
  });

  it("a stored result is shown as its own report; without a retained photograph it says so and invents nothing", async () => {
    withUser([["GET", "/api/me/predictions/p1/report", okData({ id: "p1", created_at: 1700000000, crop: "Tomato", disease: "Late blight", raw_label: "Tomato___Late_blight", is_healthy: false, status: "CONFIRMED",
      tier: { key: "CONFIRMED", label: "Confirmed", headline: "Plantify confirms this result.", meaning: "m", kind: "ok", confirmation_threshold: 0.9, probable_threshold: 0.6 }, confidence: 0.973, confidence_meaning: "the system's score for this result; not accuracy and not severity",
      image: { retained: false, url: null }, filename: null, processing_ms: 312, analysis_id: null,
      probabilities: { available: false, items: [], by_model: [], meaning: "No class probabilities exist for this result in the saved record." },
      model_outputs: [{ key: "vit", label: "ViT-B/16", predicted_label: "Tomato___Late_blight", predicted: "Tomato — Late blight", confidence: 0.99, calibrated_confidence: 0.97, agrees_with_decision: true }], fusion: null,
      verification: { summary: "Evidence agrees.", reasons: [] }, next_steps: { kind: "confirmed", items: [], note: null }, disease_info: null })]]);
    renderRoot("/history/p1");
    expect(await screen.findByRole("heading", { level: 1, name: "Late blight" })).toBeInTheDocument();
    expect(screen.getByText("No photograph stored")).toBeInTheDocument();
    expect(document.querySelector("img.detail__photo")).toBeNull();
    expect(screen.getByText("Model output")).toBeInTheDocument();
    expect(screen.getByTestId("no-probabilities")).toHaveTextContent("No class probabilities exist");
  });

  it("a result that belongs to someone else (or does not exist) is a plain not-found", async () => {
    withUser([["GET", "/api/me/predictions/zzz/report", fail("not_found", "No such saved result.", 404)]]);
    renderRoot("/history/zzz");
    expect(await screen.findByText("Result not found")).toBeInTheDocument();
  });

  it("settings: image retention is off by default and saved through the API; deletion needs the typed word", async () => {
    const f = withUser([["PATCH", "/api/account/preferences", (init) => okData({ ...USER.preferences, ...JSON.parse(init.body) })], ["GET", "/api/auth/sessions", okData({ items: [{ current: true, created_at: 1, last_seen_at: Date.now() / 1000, method: "email", device: "Edge" }] })]]);
    renderRoot("/settings");
    const toggle = await screen.findByRole("switch", { name: /Keep my photographs with my results/ });
    expect(toggle).not.toBeChecked();
    fireEvent.click(toggle);
    await waitFor(() => expect(JSON.parse(f.calls.find((c) => c.method === "PATCH").init.body)).toEqual({ retain_images: true }));
    await waitFor(() => expect(screen.getByRole("switch", { name: /Keep my photographs with my results/ })).toBeChecked());
    const send = screen.getByRole("button", { name: "Delete my account permanently" });
    expect(send).toBeDisabled();
    fireEvent.change(within(screen.getByRole("heading", { name: "Delete my account" }).closest("section")).getByRole("textbox"), { target: { value: "delete" } });
    expect(send).toBeDisabled();                                                                             // case matters
    fireEvent.change(within(screen.getByRole("heading", { name: "Delete my account" }).closest("section")).getByRole("textbox"), { target: { value: "DELETE" } });
    expect(send).toBeDisabled();                                                                             // the word alone is not enough: the password is needed too
    fireEvent.change(within(screen.getByRole("heading", { name: "Delete my account" }).closest("section")).getByLabelText("Your password"), { target: { value: "Correct-Horse-9-Battery" } });
    expect(send).toBeEnabled();
  });

  it("settings: username / email change asks for the current password and sends only what changed", async () => {
    const f = withUser([["GET", "/api/auth/sessions", okData({ items: [] })], ["PATCH", "/api/account/identity", (init) => okData({ ...USER, ...JSON.parse(init.body), username: JSON.parse(init.body).username || USER.username })]]);
    renderRoot("/settings");
    const card = (await screen.findByRole("heading", { name: "Username and email" })).closest("section");
    expect(within(card).getByLabelText("Username")).toHaveValue("asha");
    expect(within(card).queryByLabelText("Current password")).toBeNull();                                      // appears only once something changed
    fireEvent.change(within(card).getByLabelText("Username"), { target: { value: "asha.k" } });
    const save = within(card).getByRole("button", { name: "Save username / email" });
    expect(save).toBeDisabled();
    fireEvent.change(within(card).getByLabelText("Current password"), { target: { value: PW } });
    expect(save).toBeEnabled();
    fireEvent.click(save);
    await waitFor(() => expect(f.calls.some((c) => c.method === "PATCH" && c.url.endsWith("/api/account/identity"))).toBe(true));
    expect(JSON.parse(f.calls.find((c) => c.url.endsWith("/api/account/identity")).init.body)).toEqual({ username: "asha.k", current_password: PW });
  });

  it("settings: a taken username is reported on the field", async () => {
    withUser([["GET", "/api/auth/sessions", okData({ items: [] })], ["PATCH", "/api/account/identity", fail("username_taken", "That username is already taken.", 409, { field: "username" })]]);
    renderRoot("/settings");
    const card = (await screen.findByRole("heading", { name: "Username and email" })).closest("section");
    fireEvent.change(within(card).getByLabelText("Username"), { target: { value: "bob" } });
    fireEvent.change(within(card).getByLabelText("Current password"), { target: { value: PW } });
    fireEvent.click(within(card).getByRole("button", { name: "Save username / email" }));
    expect(await within(card).findByText("That username is already taken.")).toBeInTheDocument();
  });

  it("settings: change password needs the current one, a long enough new one and a matching confirmation; it reports the other devices signed out", async () => {
    const f = withUser([["GET", "/api/auth/sessions", okData({ items: [] })], ["POST", "/api/account/password", okData({ changed: true, other_sessions_signed_out: 2 })]]);
    renderRoot("/settings");
    const card = (await screen.findByRole("heading", { name: "Change password" })).closest("section");
    const change = within(card).getByRole("button", { name: "Change password" });
    expect(change).toBeDisabled();
    fireEvent.change(within(card).getByLabelText("Current password"), { target: { value: PW } });
    fireEvent.change(within(card).getByLabelText("New password"), { target: { value: "short" } });
    fireEvent.change(within(card).getByLabelText("Confirm new password"), { target: { value: "short" } });
    expect(change).toBeDisabled();
    fireEvent.change(within(card).getByLabelText("New password"), { target: { value: "Second-Secret-Pass-42" } });
    expect(change).toBeDisabled();                                                                             // confirmation no longer matches
    expect(within(card).getByText("The two new passwords do not match.")).toBeInTheDocument();
    fireEvent.change(within(card).getByLabelText("Confirm new password"), { target: { value: "Second-Secret-Pass-42" } });
    expect(change).toBeEnabled();
    fireEvent.click(change);
    expect(await within(card).findByRole("status")).toHaveTextContent("Password changed; 2 other devices were signed out");
    expect(JSON.parse(f.calls.find((c) => c.url.endsWith("/api/account/password")).init.body)).toEqual({ current_password: PW, new_password: "Second-Secret-Pass-42", confirm_password: "Second-Secret-Pass-42" });
    expect(within(card).getByLabelText("Current password")).toHaveValue("");                                    // every password field is emptied afterwards
    expect(within(card).getByLabelText("New password")).toHaveValue("");
  });

  it("settings: a wrong current password is reported on that field", async () => {
    withUser([["GET", "/api/auth/sessions", okData({ items: [] })], ["POST", "/api/account/password", fail("wrong_password", "Your current password is not correct.", 403, { field: "current_password" })]]);
    renderRoot("/settings");
    const card = (await screen.findByRole("heading", { name: "Change password" })).closest("section");
    fireEvent.change(within(card).getByLabelText("Current password"), { target: { value: "wrong-password-1" } });
    fireEvent.change(within(card).getByLabelText("New password"), { target: { value: "Second-Secret-Pass-42" } });
    fireEvent.change(within(card).getByLabelText("Confirm new password"), { target: { value: "Second-Secret-Pass-42" } });
    fireEvent.click(within(card).getByRole("button", { name: "Change password" }));
    expect(await within(card).findByText("Your current password is not correct.")).toBeInTheDocument();
  });

  it("settings: account deletion needs the typed word AND the password, then signs out", async () => {
    const f = withUser([["GET", "/api/auth/sessions", okData({ items: [] })], ["POST", "/api/account/delete", okData({ deleted: true, removed: {} })], ["POST", "/api/auth/logout", okData({ authenticated: false })]]);
    renderRoot("/settings");
    const section = (await screen.findByRole("heading", { name: "Delete my account" })).closest("section");
    const del = within(section).getByRole("button", { name: "Delete my account permanently" });
    expect(del).toBeDisabled();
    fireEvent.change(within(section).getByLabelText("Your password"), { target: { value: PW } });
    expect(del).toBeDisabled();                                                                                // the word is still missing
    fireEvent.change(within(section).getByRole("textbox"), { target: { value: "delete" } });
    expect(del).toBeDisabled();                                                                                // case matters
    fireEvent.change(within(section).getByRole("textbox"), { target: { value: "DELETE" } });
    expect(del).toBeEnabled();
    fireEvent.click(del);
    await waitFor(() => expect(f.calls.some((c) => c.url.endsWith("/api/account/delete"))).toBe(true));
    expect(JSON.parse(f.calls.find((c) => c.url.endsWith("/api/account/delete")).init.body)).toEqual({ password: PW, confirm: "DELETE" });
  });

  it("settings: no phone, SMS, contact or verification-code element", async () => {
    withUser([["GET", "/api/auth/sessions", okData({ items: [] })]]);
    renderRoot("/settings");
    await screen.findByRole("heading", { name: "Change password" });
    expect(screen.queryByText(/mobile number|SMS|phone number|verification code|Verified contacts|resend/i)).toBeNull();
  });

  it("profile: shows the username, the email and the member-since date, and no phone number", async () => {
    withUser([["GET", "/api/account/options", okData({ languages: [], farming_roles: [], themes: [], crops: ["Tomato"] })]]);
    renderRoot("/profile");
    expect(await screen.findByText("asha@example.com")).toBeInTheDocument();
    expect(screen.getByText("@asha")).toBeInTheDocument();
    expect(screen.getByText(/Member since/)).toBeInTheDocument();
    expect(screen.queryByText(/mobile|phone|SMS|verified/i)).toBeNull();
  });

  it("choosing the dark theme applies it immediately", async () => {
    withUser([["PATCH", "/api/account/preferences", (init) => okData({ ...USER.preferences, ...JSON.parse(init.body) })], ["GET", "/api/auth/sessions", okData({ items: [] })]]);
    renderRoot("/settings");
    fireEvent.click(await screen.findByLabelText("Dark"));
    await waitFor(() => expect(document.documentElement.getAttribute("data-theme")).toBe("dark"));
  });

  it("assistant: the first question creates a conversation, stores the exchange and lists it", async () => {
    const f = withUser([["GET", "/api/chatbot/suggestions", okData({ example_questions: ["What is late blight?"], crops: ["Tomato"] })],
      ["GET", "/api/me/conversations", okData({ items: [], total: 0 })],
      ["POST", "/api/me/conversations/c1/messages", okData({ reply: { answer: "Late blight causes dark lesions.", grounded: true, sources: [{ title: "Late blight", section: "Symptoms", document: "kb/x.md", rank: 1 }], notes: [] }, conversation: { id: "c1", title: "x" } })],
      ["POST", "/api/me/conversations", okData({ id: "c1", title: "New conversation", context_label: null, messages: [] }, 201)]]);
    renderRoot("/assistant");
    fireEvent.change(await screen.findByLabelText("Your question"), { target: { value: "What is late blight?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText("Late blight causes dark lesions.")).toBeInTheDocument();
    expect(f.calls.filter((c) => c.method === "POST" && c.url.endsWith("/api/me/conversations")).length).toBe(1);
    expect(screen.getByText("From the knowledge base")).toBeInTheDocument();
    expect(screen.getByText("Sources (1)")).toBeInTheDocument();
  });

  it("the admin page is closed to normal users (they are sent to their dashboard and no admin request is made)", async () => {
    const f = withUser([["GET", "/api/me/dashboard", okData({ total_analyses: 0, analyses_last_30_days: 0, by_tier: {}, frequent_crops: [], recent_predictions: [], daily_counts: [], conversation_count: 0, recent_conversations: [], average_processing_ms: null, profile_completion: USER.profile_completion, activity: [] })], ["GET", "/api/health", okData({})]]);
    renderRoot("/admin");
    expect(await screen.findByRole("heading", { level: 1, name: /Asha\./ })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Administration" })).toBeNull();
    expect(f.calls.some((c) => c.url.includes("/api/admin/"))).toBe(false);
  });

  it("navigation: every destination is a real link, the admin entry exists only for admins", async () => {
    withUser([["GET", "/api/me/dashboard", okData({ total_analyses: 0, analyses_last_30_days: 0, by_tier: {}, frequent_crops: [], recent_predictions: [], daily_counts: [], conversation_count: 0, recent_conversations: [], average_processing_ms: null, profile_completion: USER.profile_completion, activity: [] })], ["GET", "/api/health", okData({})]]);
    renderRoot("/");
    const nav = await screen.findByRole("navigation", { name: "Main" });
    for (const name of ["Dashboard", "Detect", "Camera", "Assistant", "History", "Models", "About"]) expect(within(nav).getByRole("link", { name })).toHaveAttribute("href");
    expect(within(nav).queryByRole("link", { name: "Admin" })).toBeNull();
  });
});

describe("confusion matrix explorer", () => {
  const classes = ["Tomato___Late_blight", "Tomato___Early_blight", "Potato___healthy", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"];
  const matrix = [[90, 6, 0, 0], [3, 95, 0, 0], [0, 0, 100, 0], [0, 0, 1, 99]];
  const mistakes = [{ actual: classes[0], predicted: classes[1], count: 6, actual_total: 96 }, { actual: classes[1], predicted: classes[0], count: 3, actual_total: 98 }, { actual: classes[3], predicted: classes[2], count: 1, actual_total: 100 },
    { actual: classes[3], predicted: classes[0], count: 1, actual_total: 100 }];
  const payload = (name) => ({ eval_name: name, model: name, classes, matrix, n_test_images: 394, correct: 384, accuracy: 0.97, mistakes, evidence_kind: "laboratory_test_split" });
  const models = [{ key: "vit", label: "ViT-B/16", eval_name: "vit_b16_v1" }, { key: "mobilenetv2", label: "MobileNetV2", eval_name: "mnv2_v1" }, { key: "cnn", label: "Custom CNN", eval_name: "cnn_v1" }];

  it("formats long names readably", () => {
    expect(prettyClass("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot")).toEqual({ crop: "Corn (maize)", disease: "Cercospora leaf spot Gray leaf spot", label: "Corn (maize) · Cercospora leaf spot Gray leaf spot" });
  });

  it("shows one matrix at a time, switches with the selector, explains the colours and shows three mix-ups first", async () => {
    const f = mockFetch([["GET", "/api/model/confusion-matrix-data/", (_i, url) => okData(payload(decodeURIComponent(url.split("/").pop())))]]);
    render(<ConfusionExplorer models={models} />);
    expect(screen.getAllByRole("tab").map((t) => t.textContent)).toEqual(["ViT-B/16", "MobileNetV2", "Custom CNN (archived)"]);
    expect(await screen.findByRole("img", { name: /Confusion matrix of 4 diseases/ })).toBeInTheDocument();
    expect(document.querySelectorAll(".cm__svg").length).toBe(1);
    expect(screen.getAllByText(/Actual disease/).length).toBeGreaterThan(0);            // axis title inside the chart and the plain-language explanation
    expect(screen.getAllByText(/Predicted disease/).length).toBeGreaterThan(0);
    expect(screen.getByText(/Cells on the diagonal/)).toBeInTheDocument();
    expect(screen.getByText(/Darker cells/)).toBeInTheDocument();
    expect(screen.getByText("The three biggest mix-ups")).toBeInTheDocument();
    expect(document.querySelectorAll(".mixups li").length).toBe(3);
    expect(screen.getByText("Show all remaining mistakes (1)")).toBeInTheDocument();
    expect(screen.getByText(/laboratory test split/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "MobileNetV2" }));
    await waitFor(() => expect(f.calls.some((c) => c.url.endsWith("/mnv2_v1"))).toBe(true));
    expect(screen.getByRole("tab", { name: "MobileNetV2" })).toHaveAttribute("aria-selected", "true");
    expect(document.querySelectorAll(".cm__svg").length).toBe(1);
  });

  it("keyboard users can read a cell: arrow keys move the cursor and the tooltip names both classes and the count", async () => {
    mockFetch([["GET", "/api/model/confusion-matrix-data/", okData(payload("vit_b16_v1"))]]);
    render(<ConfusionExplorer models={models} />);
    const svg = await screen.findByRole("img", { name: /Confusion matrix/ });
    svg.focus();
    fireEvent.keyDown(svg, { key: "ArrowRight" });                                  // row 0 (Late blight), column 1 (Early blight)
    const tip = await screen.findByRole("status");
    expect(tip).toHaveTextContent("Tomato · Late blight");
    expect(tip).toHaveTextContent("Tomato · Early blight");
    expect(tip).toHaveTextContent("Mistake: 6 images");
    fireEvent.keyDown(svg, { key: "ArrowLeft" });
    expect(await screen.findByRole("status")).toHaveTextContent("Correct: 90 of 96");
  });

  it("opens full screen and closes it with Escape", async () => {
    mockFetch([["GET", "/api/model/confusion-matrix-data/", okData(payload("vit_b16_v1"))]]);
    render(<ConfusionExplorer models={models} />);
    await screen.findByRole("img", { name: /Confusion matrix/ });
    fireEvent.click(screen.getByRole("button", { name: /Full screen/ }));
    expect(screen.getByRole("dialog", { name: /full screen/i })).toBeInTheDocument();
    fireEvent.keyDown(document, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("reports an unreadable matrix instead of drawing something", async () => {
    mockFetch([["GET", "/api/model/confusion-matrix-data/", fail("not_found", "No evaluation data exists for this model.", 404)]]);
    render(<ConfusionExplorer models={models} />);
    expect(await screen.findByText("Matrix unavailable")).toBeInTheDocument();
    expect(document.querySelector(".cm__svg")).toBeNull();
  });
});

describe("return-to path after sign-in", async () => {
  const { nextPath } = await import("../pages/Auth.jsx");
  it("accepts plain in-app paths only", () => {
    expect(nextPath({ from: "/history?page=2" })).toBe("/history?page=2");
    for (const bad of ["//evil.example", "/\\evil.example","https://evil.example", "javascript:alert(1)", "/a b", undefined]) expect(nextPath({ from: bad })).toBe("/");
    expect(nextPath(null)).toBe("/");
  });
});
