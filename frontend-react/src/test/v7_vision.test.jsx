import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Root from "../Root.jsx";
import { AuthProvider } from "../auth/AuthContext.jsx";
import { setCsrfToken } from "../api/client.js";
import { AiVisionCard, AssessmentView } from "../components/AiVision.jsx";

// The photo-analysis UI as the page shows it. Every server reply is scripted: this proves consent gating, labelling (ML vs AI vs retrieved text), the follow-up flow and that nothing
// is presented as a diagnosis or a confidence figure. It says nothing about how well a real model reads leaves.
const reply = (body, status = 200) => Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body), blob: () => Promise.resolve(new Blob(["x"])) });
const okData = (data, status = 200) => reply({ success: true, data }, status);
const fail = (code, message, status = 400, details) => reply({ success: false, error: { code, message, details } }, status);
function mockFetch(routes) {
  const calls = [];
  const f = vi.fn((url, init = {}) => {
    const method = (init.method || "GET").toUpperCase();
    calls.push({ url: String(url), method, init });
    const path = String(url).split("?")[0];
    const hit = routes.find(([m, frag]) => m === method && path === frag) || routes.find(([m, frag]) => m === method && path.startsWith(`${frag}/`));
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
  preferences: { theme: "system", notifications: false, retain_images: false, language: "en" }, profile_completion: { percent: 38, done: 3, total: 8, missing: [] },
};
const ME_USER = ["GET", "/api/auth/me", () => okData({ authenticated: true, user: USER, csrf_token: "csrf-1", session: { expires_at: 9999999999, idle_expires_at: 9999999999, method: "email" } })];
const NOTICE = { title: "Send this photograph to an external AI provider?", version: "v-test", points: ["The photograph you choose is sent over the internet to an external AI provider.", "Your name and e-mail are never sent."] };
const imageStatus = (granted, enabled = true) => enabled
  ? { enabled: true, model: "gpt-4.1-mini", provider: "openai_compatible", detail: "auto", limits: { max_edge_px: 1024, requests_per_minute: 6, daily_per_user: 15, daily_total: 150, max_images_per_message: 2, retention_minutes: 30 },
      misconfigured: false, requires_sign_in: true, consent_notice: NOTICE, consent: { granted, version: "v-test", granted_at: granted ? 1 : null }, usage_today: { user: 0, total: 0 } }
  : { enabled: false, model: null, misconfigured: false, requires_sign_in: true };
const STATUS = (granted = false, enabled = true, shares = false) => ["GET", "/api/ai/status", () => okData({ text: { enabled: true, model: "gpt-4.1-mini", shares_user_data: shares }, image: imageStatus(granted, enabled), history_sharing: { enabled: shares }, signed_in: true })];
const ML = { available: true, raw_label: "Tomato___Early_blight", crop: "Tomato", disease: "Early blight", is_healthy: false, tier_key: "CONFIRMED", tier_label: "Confirmed", status: "CONFIRMED", fused_confidence: 0.951,
  models: [{ label: "ViT-B/16", predicted_label: "Tomato___Early_blight" }, { label: "MobileNetV2", predicted_label: "Tomato___Late_blight" }] };
const ASSESS = {
  is_plant_leaf: "yes", crop_guess: "Tomato", overall_impression: "signs_of_disease", closest_plantify_class: "Tomato___Late_blight", sufficient_for_assessment: true, summary: "Large dark patches on a tomato leaf.",
  image_quality: { overall: "fair", lighting: "uneven", focus: "sharp", background: "cluttered", leaf_clearly_visible: true, multiple_leaves: true, issues: ["Shadow across half of the leaf"] },
  visible_symptoms: [{ symptom: "dark water-soaked patches", location: "leaf edge", severity: "moderate" }],
  possible_conditions: [{ name: "Late blight", category: "fungal", visual_evidence: "greasy dark patches with pale margins", plantify_class: "Tomato___Late_blight" }],
  alternative_explanations: ["Early blight at an advanced stage"], uncertainty: { level: "moderate", explanation: "Two blights look alike." }, additional_information_needed: ["The underside of the leaf"], withheld_dosage_text: false,
};
const CMP = (verdict, label, headline) => ({ verdict, verdict_label: label, agrees: verdict === "agree" ? true : null, headline, explanation: ["ML: Tomato — Early blight. AI: Tomato — Late blight."], next_steps: ["Photograph the underside of the leaf."],
  ml_class: "Tomato___Early_blight", ai_class: "Tomato___Late_blight", caveat: "This comparison only checks whether two automated opinions name the same class. It is not a diagnosis." });
const KB = (label, name) => ({ label, name, document: "tomato/x.md", sections: [{ title: "Symptoms", text: "Verbatim knowledge-base symptom text." }], disease_info: null, provenance: "Plantify knowledge base (project-authored text, retrieved verbatim)" });
const REPORT = (over = {}) => ({ ml_result: ML, ai_assessment: ASSESS, comparison: CMP("partial", "Same crop, different condition", "The AI and the ML result agree on the crop but not on the condition."),
  model: "gpt-4.1-mini", knowledge: { ml_class: KB("Tomato___Early_blight", "Tomato — Early blight"), ai_class: KB("Tomato___Late_blight", "Tomato — Late blight") }, report_id: "r1", ...over });
const file = () => new File(["abc"], "leaf.jpg", { type: "image/jpeg" });
const renderCard = (props = {}) => render(<MemoryRouter><AuthProvider><AiVisionCard predictionId="p1" file={file()} photoRetained={false} {...props} /></AuthProvider></MemoryRouter>);
beforeEach(() => { vi.restoreAllMocks(); setCsrfToken(null); URL.createObjectURL = vi.fn(() => "blob:preview"); URL.revokeObjectURL = vi.fn(); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("the AI visual assessment on the result page", () => {
  it("says plainly that the feature is off, and offers nothing to click", async () => {
    mockFetch([ME_USER, STATUS(false, false), ["GET", "/api/ai/vision/report", () => fail("not_found", "none", 404)]]);
    renderCard();
    expect(await screen.findByTestId("ai-vision-off")).toHaveTextContent(/switched off/i);
    expect(screen.queryByTestId("ai-run")).toBeNull();
  });

  it("shows nothing at all to a signed-out visitor", async () => {
    mockFetch([["GET", "/api/auth/me", () => okData({ authenticated: false, user: null, csrf_token: "c" })]]);
    const { container } = renderCard();
    await new Promise((r) => setTimeout(r, 30));
    expect(container.querySelector("[data-testid=ai-vision-card]")).toBeNull();
  });

  it("asks for consent first and sends NOTHING until the box is ticked and the button pressed", async () => {
    const f = mockFetch([ME_USER, STATUS(false), ["GET", "/api/ai/vision/report", () => fail("not_found", "none", 404)],
      ["POST", "/api/ai/consent", () => okData({ consent: { granted: true } })], ["POST", "/api/ai/vision/analyze", () => okData(REPORT())]]);
    renderCard();
    fireEvent.click(await screen.findByTestId("ai-run"));
    const panel = await screen.findByTestId("consent-panel");
    expect(panel).toHaveTextContent(/external AI provider/);
    expect(f.calls.some((c) => c.url.includes("/api/ai/vision/analyze"))).toBe(false);
    const agree = within(panel).getByRole("button", { name: "Agree and continue" });
    expect(agree).toBeDisabled();
    fireEvent.click(within(panel).getByRole("checkbox"));
    fireEvent.click(agree);
    await screen.findByTestId("ai-assessment");
    const consentCall = f.calls.find((c) => c.url.endsWith("/api/ai/consent") && c.method === "POST");
    expect(JSON.parse(consentCall.init.body)).toEqual({ accept: true, version: "v-test" });
    const analyze = f.calls.find((c) => c.url.includes("/api/ai/vision/analyze"));
    expect(analyze.init.body.get("prediction_id")).toBe("p1") ;
    expect(analyze.init.body.get("image").name).toBe("leaf.jpg");
  });

  it("with consent already given it goes straight to the analysis", async () => {
    const f = mockFetch([ME_USER, STATUS(true), ["GET", "/api/ai/vision/report", () => fail("not_found", "none", 404)], ["POST", "/api/ai/vision/analyze", () => okData(REPORT())]]);
    renderCard();
    fireEvent.click(await screen.findByTestId("ai-run"));
    await screen.findByTestId("ai-assessment");
    expect(screen.queryByTestId("consent-panel")).toBeNull();
    expect(f.calls.filter((c) => c.url.includes("/api/ai/vision/analyze")).length).toBe(1);
  });

  it("keeps the ML result, the AI opinion and the comparison in three labelled parts", async () => {
    mockFetch([ME_USER, STATUS(true), ["GET", "/api/ai/vision/report", () => okData(REPORT())]]);
    renderCard();
    const view = await screen.findByTestId("ai-assessment");
    const ml = within(view).getByTestId("ai-part-ml"), ai = within(view).getByTestId("ai-part-ai"), cmp = within(view).getByTestId("ai-part-comparison");
    expect(ml).toHaveTextContent("A. Plantify ML result");
    expect(ml).toHaveTextContent("unchanged");
    expect(ml).toHaveTextContent("Tomato — Early blight");
    expect(ml).toHaveTextContent("95.1 %");                                  // the ORIGINAL ML confidence...
    expect(ai).not.toHaveTextContent("95.1");                                // ...never appears in the AI part
    expect(ml).toHaveTextContent("MobileNetV2: Tomato — Late blight");
    expect(ai).toHaveTextContent("B. AI visual assessment");
    expect(ai).toHaveTextContent("opinion — not a diagnosis");
    expect(within(ai).getByTestId("ai-symptoms")).toHaveTextContent("dark water-soaked patches");
    expect(within(ai).getByTestId("ai-conditions")).toHaveTextContent("greasy dark patches");
    expect(ai).toHaveTextContent("Alternative explanations");
    expect(within(ai).getByTestId("ai-uncertainty")).toHaveTextContent("moderate uncertainty");
    expect(within(ai).getByTestId("ai-uncertainty")).toHaveTextContent("not a probability");
    expect(ai.textContent).not.toMatch(/\d\s?%/);                            // the AI part carries no percentage
    expect(within(ai).getByTestId("ai-quality")).toHaveTextContent("Photo quality: fair");
    expect(within(ai).getByTestId("ai-quality")).toHaveTextContent("Shadow across half of the leaf");
    expect(within(cmp).getByTestId("agreement-indicator")).toHaveTextContent("Same crop, different condition");
    expect(within(cmp).getByTestId("ai-next-steps")).toHaveTextContent("underside");
    expect(cmp).toHaveTextContent("It is not a diagnosis");
  });

  it("labels retrieved knowledge-base text separately and offers it for both classes", async () => {
    mockFetch([ME_USER, STATUS(true), ["GET", "/api/ai/vision/report", () => okData(REPORT())]]);
    renderCard();
    const blocks = await screen.findAllByTestId("ai-knowledge");
    expect(blocks).toHaveLength(2);
    expect(blocks[0]).toHaveTextContent("About the ML class: Tomato — Early blight");
    expect(blocks[1]).toHaveTextContent("About the AI's class: Tomato — Late blight");
    expect(screen.getByText(/verified source text/)).toBeInTheDocument();
  });

  it.each([["agree", "Same class"], ["disagree", "Disagree"], ["insufficient", "AI: photo insufficient"], ["ai_outside_scope", "AI: outside supported crops"]])("shows the %s verdict", (verdict, label) => {
    render(<MemoryRouter><AssessmentView report={REPORT({ comparison: CMP(verdict, label, "headline text") })} predictionId="p1" /></MemoryRouter>);
    expect(screen.getByTestId("agreement-indicator")).toHaveTextContent(label);
  });

  it("shows an insufficient photograph as a warning, not as an answer", () => {
    render(<MemoryRouter><AssessmentView report={REPORT({ ai_assessment: { ...ASSESS, sufficient_for_assessment: false, possible_conditions: [], closest_plantify_class: null } })} predictionId="p1" /></MemoryRouter>);
    expect(screen.getByText("The photograph is not enough for an assessment")).toBeInTheDocument();
    expect(screen.queryByTestId("ai-conditions")).toBeNull();
  });

  it("a provider failure leaves the ML result alone and says so", async () => {
    mockFetch([ME_USER, STATUS(true), ["GET", "/api/ai/vision/report", () => fail("not_found", "none", 404)],
      ["POST", "/api/ai/vision/analyze", () => fail("ai_unreachable", "The AI service could not be used: the AI service could not be reached. Your ML result is unaffected.", 502)]]);
    renderCard();
    fireEvent.click(await screen.findByTestId("ai-run"));
    expect(await screen.findByRole("alert")).toHaveTextContent(/ML result is unaffected/);
    expect(screen.queryByTestId("ai-assessment")).toBeNull();
  });

  it("explains the daily limit instead of failing silently", async () => {
    mockFetch([ME_USER, STATUS(true), ["GET", "/api/ai/vision/report", () => fail("not_found", "none", 404)],
      ["POST", "/api/ai/vision/analyze", () => fail("ai_limit_user", "The AI service could not be used: you have reached today's limit of AI-assisted answers.", 429)]]);
    renderCard();
    fireEvent.click(await screen.findByTestId("ai-run"));
    expect(await screen.findByRole("alert")).toHaveTextContent(/today's limit/);
  });

  it("links to the assistant with the saved report as context", async () => {
    mockFetch([ME_USER, STATUS(true), ["GET", "/api/ai/vision/report", () => okData(REPORT())]]);
    renderCard();
    expect(await screen.findByRole("link", { name: "Ask the assistant to explain" })).toHaveAttribute("href", "/assistant");
  });

  it("withdrawing consent calls the server", async () => {
    const f = mockFetch([ME_USER, STATUS(true), ["GET", "/api/ai/vision/report", () => fail("not_found", "none", 404)], ["DELETE", "/api/ai/consent", () => okData({ images_deleted: 0 })]]);
    renderCard();
    fireEvent.click(await screen.findByRole("button", { name: /Withdraw my consent/ }));
    await waitFor(() => expect(f.calls.some((c) => c.method === "DELETE" && c.url.endsWith("/api/ai/consent"))).toBe(true));
  });
});

// ================================================================================================================ the assistant chat
const renderAssistant = (state) => render(<MemoryRouter initialEntries={[state ? { pathname: "/assistant", state } : "/assistant"]}><AuthProvider><Root /></AuthProvider></MemoryRouter>);
const CHAT_BASE = [["GET", "/api/chatbot/suggestions", okData({ crops: [], example_questions: [], groups: [{ title: "Plant diseases", questions: ["Q1?"] }] })], ["GET", "/api/me/conversations", okData({ items: [], total: 0 })],
  ["POST", "/api/me/conversations", () => okData({ id: "c1", title: "New conversation", messages: [] }, 201)],
  ["GET", "/api/chatbot/status", okData({ ai: { enabled: true, provider: "openai_compatible", model: "gpt-4.1-mini", shares_user_data: false, requires_sign_in: true, daily_limit_per_user: 40, misconfigured: false }, signed_in: true })]];
const VISION_REPLY = (over = {}) => ({ reply: { answer: "From the photo: dark ringed spots on the lower leaf.", grounded: false, sources: [], notes: ["AI visual interpretation of your photograph. It is an opinion, not a confirmed diagnosis, and it does not change the ML result."],
  category: "plant", evidence: { level: "ai_vision", label: "AI visual interpretation of your photograph", meaning: "m" }, ai: { model: "gpt-4.1-mini", mode: "vision", images: 1, used_records: false }, ai_status: { state: "used" }, ...over }, conversation: { id: "c1", title: "t" } });
const attach = async () => {
  const input = await screen.findByTestId("chat-file");
  fireEvent.change(input, { target: { files: [file()] } });
};

describe("photographs in the assistant chat", () => {
  it("offers no attachment when photo analysis is off", async () => {
    mockFetch([ME_USER, STATUS(false, false), ...CHAT_BASE]);
    renderAssistant();
    await screen.findByLabelText("Your question");
    expect(screen.queryByTestId("chat-file")).toBeNull();
    expect(screen.queryByTestId("vision-mode")).toBeNull();
  });

  it("explains retention and sharing, and does not upload before the user agrees", async () => {
    const f = mockFetch([ME_USER, STATUS(false), ...CHAT_BASE, ["POST", "/api/ai/consent", () => okData({ consent: { granted: true } })], ["POST", "/api/ai/chat-images", () => okData({ image_id: "img1", width: 400, height: 300, expires_in_seconds: 1800 }, 201)]]);
    renderAssistant();
    expect(await screen.findByTestId("vision-mode")).toHaveTextContent(/held in server memory for up to 30 minutes/);
    expect(screen.getByTestId("vision-mode")).toHaveTextContent(/detection history is not sent/i);
    await attach();
    expect(await screen.findByTestId("consent-panel")).toBeInTheDocument();
    expect(f.calls.some((c) => c.url.includes("/api/ai/chat-images"))).toBe(false);
    fireEvent.click(within(screen.getByTestId("consent-panel")).getByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: "Agree and continue" }));
    expect(await screen.findByTestId("attached-images")).toBeInTheDocument();
    expect(f.calls.filter((c) => c.url.includes("/api/ai/chat-images") && c.method === "POST").length).toBe(1);
  });

  it("previews the photograph, sends its id with the question, and reuses it for a follow-up without another upload", async () => {
    const asks = [];
    const f = mockFetch([ME_USER, STATUS(true), ...CHAT_BASE, ["POST", "/api/ai/chat-images", () => okData({ image_id: "img1", width: 400, height: 300, expires_in_seconds: 1800 }, 201)],
      ["POST", "/api/me/conversations/c1/messages", (init) => { asks.push(JSON.parse(init.body)); return okData(VISION_REPLY()); }]]);
    renderAssistant();
    await attach();
    const strip = await screen.findByTestId("attached-images");
    expect(within(strip).getByAltText("Preview of leaf.jpg")).toBeInTheDocument();
    fireEvent.click(within(strip).getByRole("button", { name: "Analyse this uploaded leaf" }));
    await screen.findByText(/dark ringed spots/);
    fireEvent.change(screen.getByLabelText("Your question"), { target: { value: "Why is this happening?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    await waitFor(() => expect(asks.length).toBe(2));
    expect(asks[0]).toMatchObject({ question: "Analyse this uploaded leaf", image_ids: ["img1"] });
    expect(asks[1]).toMatchObject({ question: "Why is this happening?", image_ids: ["img1"] });
    expect(f.calls.filter((c) => c.url.includes("/api/ai/chat-images") && c.method === "POST").length).toBe(1);        // one upload, two questions
  });

  it("labels the answer as an AI interpretation of the photograph, not a diagnosis", async () => {
    mockFetch([ME_USER, STATUS(true), ...CHAT_BASE, ["POST", "/api/ai/chat-images", () => okData({ image_id: "img1", width: 400, height: 300, expires_in_seconds: 1800 }, 201)],
      ["POST", "/api/me/conversations/c1/messages", () => okData(VISION_REPLY())]]);
    renderAssistant();
    await attach();
    fireEvent.click(await screen.findByRole("button", { name: "Explain the visible symptoms" }));
    expect(await screen.findByTestId("evidence-badge")).toHaveTextContent("AI visual interpretation of your photograph");
    expect(screen.getByTestId("ai-line")).toHaveTextContent(/from 1 photograph you attached \(an opinion, not a diagnosis\)/);
    expect(screen.getByText(/not a confirmed diagnosis/)).toBeInTheDocument();
  });

  it("shows two attached photographs and offers the comparison question", async () => {
    let n = 0;
    mockFetch([ME_USER, STATUS(true), ...CHAT_BASE, ["POST", "/api/ai/chat-images", () => okData({ image_id: `img${++n}`, width: 400, height: 300, expires_in_seconds: 1800 }, 201)]]);
    renderAssistant();
    await attach();
    await screen.findByTestId("attached-images");
    await attach();
    await waitFor(() => expect(screen.getAllByAltText(/Preview of/).length).toBe(2));
    expect(screen.getByRole("button", { name: "Compare these two images" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Attach a photograph" })).toBeDisabled();            // the per-message limit is reached
  });

  it("removing a photograph deletes it on the server", async () => {
    const f = mockFetch([ME_USER, STATUS(true), ...CHAT_BASE, ["POST", "/api/ai/chat-images", () => okData({ image_id: "img1", width: 4, height: 3, expires_in_seconds: 1800 }, 201)],
      ["DELETE", "/api/ai/chat-images", () => okData({ deleted: true })]]);
    renderAssistant();
    await attach();
    fireEvent.click(await screen.findByRole("button", { name: "Remove leaf.jpg" }));
    await waitFor(() => expect(f.calls.some((c) => c.method === "DELETE" && c.url.endsWith("/api/ai/chat-images/img1"))).toBe(true));
    await waitFor(() => expect(screen.queryByTestId("attached-images")).toBeNull());
  });

  it("an expired photograph is dropped from the page and the user is told to upload again", async () => {
    mockFetch([ME_USER, STATUS(true), ...CHAT_BASE, ["POST", "/api/ai/chat-images", () => okData({ image_id: "img1", width: 4, height: 3, expires_in_seconds: 1800 }, 201)],
      ["POST", "/api/me/conversations/c1/messages", () => okData({ reply: { answer: "", grounded: false, sources: [], notes: ["Photo analysis was not used for this answer: a photograph is no longer held (it expired or was deleted); upload it again. Your ML result is unaffected."],
        category: "plant", evidence: { level: "none", label: "No supported answer", meaning: "m" }, ai_status: { state: "image_expired", message: "Photo analysis was not used for this answer: a photograph is no longer held (it expired or was deleted); upload it again. Your ML result is unaffected." } }, conversation: { id: "c1", title: "t" } })]]);
    renderAssistant();
    await attach();
    fireEvent.click(await screen.findByRole("button", { name: "Analyse this uploaded leaf" }));
    expect(await screen.findAllByText(/upload it again/)).not.toHaveLength(0);
    await waitFor(() => expect(screen.queryByTestId("attached-images")).toBeNull());
  });

  it("arriving from a result page uses the saved assessment and asks the explanation question", async () => {
    const asks = [];
    mockFetch([ME_USER, STATUS(true), ...CHAT_BASE, ["POST", "/api/me/conversations/c1/messages", (init) => { asks.push(JSON.parse(init.body)); return okData(VISION_REPLY({ ai: { model: "gpt-4.1-mini", mode: "vision", images: 0, used_report: true } })); }]]);
    renderAssistant({ reportPredictionId: "p1", initialQuestion: "Explain why the ML prediction and the AI visual assessment agree or disagree for this detection." });
    expect(await screen.findByText("Using your saved AI visual assessment")).toBeInTheDocument();
    await waitFor(() => expect(asks.length).toBe(1));
    expect(asks[0].report_prediction_id).toBe("p1");
    expect(asks[0].image_ids).toBeUndefined();
    expect(await screen.findByTestId("ai-line")).toHaveTextContent(/your saved detection result/);
  });
});
