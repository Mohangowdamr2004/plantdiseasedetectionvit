import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Root from "../Root.jsx";
import { AuthProvider } from "../auth/AuthContext.jsx";
import { setCsrfToken } from "../api/client.js";

// The optional AI layer as the page shows it. The server's replies are scripted here: this proves the labelling and the safety of the rendering, not the quality of any model.
const reply = (body, status = 200) => Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body) });
const okData = (data, status = 200) => reply({ success: true, data }, status);
function mockFetch(routes) {
  const calls = [];
  const f = vi.fn((url, init = {}) => {
    const method = (init.method || "GET").toUpperCase();
    calls.push({ url: String(url), method, init });
    const path = String(url).split("?")[0];
    const hit = routes.find(([m, frag]) => m === method && path === frag) || routes.find(([m, frag]) => m === method && path.startsWith(`${frag}/`));            // an exact match wins over a prefix match, whatever the order
    if (hit) return typeof hit[2] === "function" ? hit[2](init, String(url)) : hit[2];
    return reply({ success: false, error: { code: "unmocked", message: `unmocked ${method} ${url}` } }, 500);
  });
  vi.stubGlobal("fetch", f);
  f.calls = calls;
  return f;
}
const USER = {
  id: "u1", full_name: "Asha Kumar", role: "user", status: "active", created_at: 1700000000, username: "asha", email: "asha@example.com", has_password: true,
  profile: { language: "en", country: null, state: null, district: null, farming_role: null, farming_role_label: null, preferred_crops: [], has_photo: false },
  preferences: { theme: "system", notifications: false, retain_images: false, language: "en" },
  profile_completion: { percent: 38, done: 3, total: 8, missing: [] },
};
const ME_USER = ["GET", "/api/auth/me", () => okData({ authenticated: true, user: USER, csrf_token: "csrf-1", session: { expires_at: 9999999999, idle_expires_at: 9999999999, method: "email" } })];
const ME_ANON = ["GET", "/api/auth/me", () => okData({ authenticated: false, user: null, csrf_token: "csrf-0" })];
const renderRoot = (path) => render(<MemoryRouter initialEntries={[path]}><AuthProvider><Root /></AuthProvider></MemoryRouter>);
const STATUS_ON = (shares = false) => ["GET", "/api/chatbot/status", okData({ ai: { enabled: true, provider: "anthropic", model: "claude-sonnet-5-5", shares_user_data: shares, requires_sign_in: true, daily_limit_per_user: 40, misconfigured: false }, signed_in: true })];
const STATUS_OFF = ["GET", "/api/chatbot/status", okData({ ai: { enabled: false, provider: null, model: null, shares_user_data: false, requires_sign_in: true, daily_limit_per_user: null, misconfigured: false }, signed_in: true })];
const BASE = [["GET", "/api/chatbot/suggestions", okData({ crops: [], example_questions: [], groups: [{ title: "Plant diseases", questions: ["Q1?"] }] })], ["GET", "/api/me/conversations", okData({ items: [], total: 0 })],
  ["POST", "/api/me/conversations", () => okData({ id: "c1", title: "New conversation", messages: [] }, 201)]];
const EV = (level, label) => ({ level, label, meaning: "m" });
beforeEach(() => { vi.restoreAllMocks(); setCsrfToken(null); });
afterEach(() => { vi.unstubAllGlobals(); });

async function askOne(q) {
  fireEvent.change(await screen.findByLabelText("Your question"), { target: { value: q } });
  fireEvent.click(screen.getByRole("button", { name: "Ask" }));
}

describe("AI mode banner", () => {
  it("is absent when the server has no AI provider configured", async () => {
    mockFetch([ME_USER, STATUS_OFF, ...BASE]);
    renderRoot("/assistant");
    await screen.findByLabelText("Your question");
    await waitFor(() => expect(screen.queryByTestId("ai-mode")).toBeNull());
  });

  it("states the model and that records are NOT sent when data sharing is off", async () => {
    mockFetch([ME_USER, STATUS_ON(false), ...BASE]);
    renderRoot("/assistant");
    const b = await screen.findByTestId("ai-mode");
    expect(b).toHaveTextContent("AI-assisted answers on");
    expect(b).toHaveTextContent("claude-sonnet-5-5");
    expect(b).toHaveTextContent("Your records are not sent to the AI provider");
  });

  it("discloses data sharing when the operator enabled it", async () => {
    mockFetch([ME_USER, STATUS_ON(true), ...BASE]);
    renderRoot("/assistant");
    expect(await screen.findByTestId("ai-mode")).toHaveTextContent("de-identified summary of your own records may be sent");
  });

  it("a signed-out visitor is sent to the sign-in page, so no AI status is requested or shown", async () => {
    const f = mockFetch([ME_ANON, STATUS_ON(), ...BASE]);
    renderRoot("/assistant");
    expect(await screen.findByText("Sign in with your username or email and your password.")).toBeInTheDocument();
    expect(screen.queryByTestId("ai-mode")).toBeNull();
    expect(f.calls.some((c) => c.url.includes("/api/chatbot/ask"))).toBe(false);
  });

  it("a status failure never breaks the page", async () => {
    mockFetch([ME_USER, ...BASE]);                      // /api/chatbot/status is unmocked -> 500
    renderRoot("/assistant");
    expect(await screen.findByLabelText("Your question")).toBeInTheDocument();
    expect(screen.queryByTestId("ai-mode")).toBeNull();
  });
});

describe("AI-written text is labelled and the verified text stays visible", () => {
  it("a records answer shows the AI badge, the model, and the computed answer in an open 'verified' box", async () => {
    mockFetch([ME_USER, STATUS_ON(true), ...BASE,
      ["POST", "/api/me/conversations/c1/messages", okData({ reply: { answer: "Your tomatoes (D1, D2) had **early blight**.", grounded: true, answer_type: "ai_composed", category: "personal", sources: [], notes: ["AI-written text built on the verified text shown below. It is not verified; double-check anything important."],
        follow_ups: [], evidence: EV("ai_records", "AI answer using your records"), verified: { answer: "You have **6 saved detections**.", evidence: EV("user_data", "Your Plantify records"), category: "personal" },
        ai: { provider: "anthropic", model: "claude-sonnet-5-5", mode: "records", used_records: true, retrieved_sources: 1 }, ai_status: { state: "used" }, actions: [] }, conversation: { id: "c1", title: "t" } })]]);
    renderRoot("/assistant");
    await askOne("How many plants have I analysed?");
    expect(await screen.findByTestId("evidence-badge")).toHaveTextContent("AI answer using your records");
    expect(screen.getByTestId("evidence-badge").className).toContain("badge--warn");
    expect(screen.getByTestId("ai-line")).toHaveTextContent("Written by an AI model (claude-sonnet-5-5) using your records and 1 retrieved source. Not verified.");
    const v = screen.getByTestId("verified-block");
    expect(v).toHaveAttribute("open");
    expect(v).toHaveTextContent("Verified: computed from your saved records");
    expect(within(v).getByText("6 saved detections")).toBeInTheDocument();
    expect(screen.getByText(/early blight/)).toBeInTheDocument();
  });

  it("a knowledge-base answer keeps its sources and puts the retrieved text in a closed box", async () => {
    mockFetch([ME_USER, STATUS_ON(), ...BASE,
      ["POST", "/api/me/conversations/c1/messages", okData({ reply: { answer: "Late blight causes dark lesions [S1].", grounded: true, answer_type: "ai_composed", category: "disease",
        sources: [{ rank: 1, title: "Tomato Late Blight", section: "Symptoms", evidence_id: "doc#Symptoms" }], notes: [], follow_ups: [], evidence: EV("ai_sources", "AI answer based on cited sources"),
        verified: { answer: "Dark, water-soaked spots on leaves.", evidence: EV("knowledge_base", "Knowledge base"), category: "disease" }, ai: { provider: "anthropic", model: "claude-sonnet-5-5", mode: "sources", used_records: false, retrieved_sources: 1 },
        ai_status: { state: "used" }, actions: [] }, conversation: { id: "c1", title: "t" } })]]);
    renderRoot("/assistant");
    await askOne("What are the symptoms of tomato late blight?");
    const v = await screen.findByTestId("verified-block");
    expect(v).not.toHaveAttribute("open");
    expect(v).toHaveTextContent("Verified: the retrieved text this answer is built on");
    expect(screen.getByText(/Sources \(1\)/)).toBeInTheDocument();
    expect(screen.getByTestId("ai-line")).toHaveTextContent("1 retrieved source.");
  });

  it("a general answer is labelled as general AI knowledge and has no verified box", async () => {
    mockFetch([ME_USER, STATUS_ON(), ...BASE,
      ["POST", "/api/me/conversations/c1/messages", okData({ reply: { answer: "Paris is the capital of France.", grounded: false, answer_type: "general_ai", category: "general", sources: [], notes: [], follow_ups: [],
        evidence: EV("general_ai", "General answer from an AI model"), ai: { provider: "anthropic", model: "claude-sonnet-5-5", mode: "general", used_records: false, retrieved_sources: 0 }, ai_status: { state: "used" }, actions: [] }, conversation: { id: "c1", title: "t" } })]]);
    renderRoot("/assistant");
    await askOne("What is the capital of France?");
    expect(await screen.findByTestId("evidence-badge")).toHaveTextContent("General answer from an AI model");
    expect(screen.queryByTestId("verified-block")).toBeNull();
    expect(screen.getByTestId("ai-line")).toHaveTextContent("Written by an AI model (claude-sonnet-5-5). Not verified.");
  });

  it("when the AI could not be used the built-in answer is shown with one clear message (never duplicated)", async () => {
    const msg = "The AI assistant could not be used for this answer (the AI service could not be reached). The built-in answer is shown instead.";
    mockFetch([ME_USER, STATUS_ON(), ...BASE,
      ["POST", "/api/me/conversations/c1/messages", okData({ reply: { answer: "Dark, water-soaked spots on leaves.", grounded: true, answer_type: "grounded", category: "disease", sources: [{ rank: 1, title: "T", section: "S", evidence_id: "e" }],
        notes: [msg], follow_ups: [], evidence: EV("knowledge_base", "Knowledge base"), ai_status: { state: "unavailable", reason: "x", message: msg }, actions: [] }, conversation: { id: "c1", title: "t" } })]]);
    renderRoot("/assistant");
    await askOne("What are the symptoms of tomato late blight?");
    await screen.findByText("Dark, water-soaked spots on leaves.");
    expect(screen.getAllByText(msg)).toHaveLength(1);
    expect(screen.queryByTestId("ai-line")).toBeNull();
  });

  it("a stored conversation re-opens with its AI label and verified text", async () => {
    mockFetch([ME_USER, STATUS_ON(), ["GET", "/api/chatbot/suggestions", okData({ crops: [], example_questions: [], groups: [] })],
      ["GET", "/api/me/conversations", okData({ items: [{ id: "c9", title: "Old chat", context_label: null, created_at: 1, updated_at: 2, message_count: 2 }], total: 1 })],
      ["GET", "/api/me/conversations/c9", okData({ id: "c9", title: "Old chat", context_label: null, messages: [
        { id: 1, sender: "user", text: "Q?", at: 1700000000, grounded: null, sources: [], meta: null },
        { id: 2, sender: "assistant", text: "AI text", at: 1700000001, grounded: true, sources: [], meta: { category: "disease", evidence: EV("ai_sources", "AI answer based on cited sources"),
          verified: { answer: "Stored verified text", evidence: EV("knowledge_base", "Knowledge base") }, ai: { model: "claude-sonnet-5-5", retrieved_sources: 1 }, ai_status: { state: "used" } } }] })]]);
    renderRoot("/assistant");
    fireEvent.click(await screen.findByRole("button", { name: /^Old chat/ }));
    expect(await screen.findByTestId("evidence-badge")).toHaveTextContent("AI answer based on cited sources");
    expect(screen.getByTestId("verified-block")).toHaveTextContent("Stored verified text");
  });
});

describe("the browser never talks to an AI provider and never holds a key", () => {
  it("every request goes to this site's own /api and carries no provider credentials", async () => {
    const f = mockFetch([ME_USER, STATUS_ON(true), ...BASE,
      ["POST", "/api/me/conversations/c1/messages", okData({ reply: { answer: "ok", grounded: false, answer_type: "general_ai", category: "general", sources: [], notes: [], follow_ups: [], evidence: EV("general_ai", "General answer from an AI model"),
        ai: { provider: "anthropic", model: "m", mode: "general", used_records: false, retrieved_sources: 0 }, ai_status: { state: "used" }, actions: [] }, conversation: { id: "c1", title: "t" } })]]);
    renderRoot("/assistant");
    await askOne("hello there friend");
    await screen.findByText("ok");
    expect(f.calls.length).toBeGreaterThan(3);
    for (const c of f.calls) {
      expect(c.url.startsWith("/") && !c.url.startsWith("//")).toBe(true);
      const h = JSON.stringify(c.init.headers || {}).toLowerCase();
      expect(h).not.toContain("x-api-key");
      expect(h).not.toContain("authorization");
    }
    expect(document.body.textContent).not.toMatch(/sk-[A-Za-z0-9_-]{8,}/);
  });
});
