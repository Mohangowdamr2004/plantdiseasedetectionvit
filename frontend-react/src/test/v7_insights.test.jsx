import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Root from "../Root.jsx";
import { AuthProvider } from "../auth/AuthContext.jsx";
import { setCsrfToken } from "../api/client.js";
import { DiseaseInfoButton, ExternalLink, safeHttpsUrl } from "../components/ExternalLink.jsx";
import { Donut, Histogram, ProbabilityChart, StackedBars, TimeSeries } from "../components/InsightCharts.jsx";
import { CandidateChart, liveProbabilities } from "../components/DetectionReport.jsx";

const reply = (body, status = 200) => Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body) });
const okData = (data, status = 200) => reply({ success: true, data }, status);
function mockFetch(routes) {
  const calls = [];
  const f = vi.fn((url, init = {}) => {
    const method = (init.method || "GET").toUpperCase();
    calls.push({ url: String(url), method, init });
    const path = String(url).split("?")[0];
    for (const [m, frag, handler] of routes) if (m === method && (path === frag || path.startsWith(`${frag}/`))) return typeof handler === "function" ? handler(init, String(url)) : handler;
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
const renderRoot = (path) => render(<MemoryRouter initialEntries={[path]}><AuthProvider><Root /></AuthProvider></MemoryRouter>);
beforeEach(() => { vi.restoreAllMocks(); setCsrfToken(null); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("external links are safe", () => {
  it.each([
    ["https://extension.umn.edu/x", true], ["http://extension.umn.edu/x", false], ["javascript:alert(1)", false], ["data:text/html,hi", false], ["file:///etc/passwd", false],
    ["//evil.example/x", false], ["https://user:pw@example.com/", false], ["https://example.com/a b", false], ["https://localhost/", false], ["", false], [null, false], ["https://example.com/\"onmouseover=", false],
  ])("%s -> %s", (url, ok) => expect(Boolean(safeHttpsUrl(url))).toBe(ok));

  it("a valid link opens in a new tab with noopener noreferrer; an invalid one is plain text, never a link", () => {
    render(<><ExternalLink href="https://extension.umn.edu/x">good</ExternalLink><ExternalLink href="javascript:alert(1)">bad</ExternalLink></>);
    const a = screen.getByRole("link", { name: /good/ });
    expect(a).toHaveAttribute("target", "_blank");
    expect(a.getAttribute("rel")).toBe("noopener noreferrer");
    expect(screen.queryByRole("link", { name: /bad/ })).toBeNull();
    expect(screen.getByText("bad")).toBeInTheDocument();
  });

  it("the disease button names the source, opens in a new tab and offers alternatives", () => {
    const info = { available: true, raw_label: "Tomato___Early_blight", crop: "Tomato", disease: "Early blight", is_healthy: false, kind: "disease_page", button_label: "Read more about this disease", note: "Links go to independent third-party sites.",
      primary: { label: "t", url: "https://extension.umd.edu/resource/early-blight-tomatoes", source: "University of Maryland Extension", kind: "disease_page", verification: "listed", link_check_text: "The page answered an automated check on 2026-11-19." },
      alternatives: [{ label: "Search Cornell CALS", url: "https://cals.cornell.edu/search?q=x", source: "Cornell CALS", kind: "search" }, { label: "bad", url: "javascript:alert(1)", source: "x", kind: "search" }] };
    render(<DiseaseInfoButton info={info} />);
    const a = screen.getByTestId("disease-info-link");
    expect(a).toHaveTextContent("Read more about this disease");
    expect(a).toHaveAttribute("href", "https://extension.umd.edu/resource/early-blight-tomatoes");
    expect(a).toHaveAttribute("target", "_blank");
    expect(a.getAttribute("rel")).toBe("noopener noreferrer");
    expect(screen.getByTestId("disease-info")).toHaveTextContent("University of Maryland Extension");
    expect(screen.getAllByRole("link").length).toBe(2);               // the unsafe alternative is not rendered
  });

  it("renders nothing when the only link is unsafe", () => {
    const { container } = render(<DiseaseInfoButton info={{ primary: { url: "http://insecure.example.com/x", source: "s" }, alternatives: [] }} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("charts use only the values they are given", () => {
  it("probability bars show every real value, a table view, and scale to 100 % (never to the largest bar)", () => {
    render(<ProbabilityChart title="Candidates" items={[{ label: "Tomato — Early blight", probability: 0.62 }, { label: "Tomato — Late blight", probability: 0.21 }]} other={0.17} otherLabel="All other 34 classes combined" />);
    const rows = screen.getAllByRole("listitem");
    expect(rows.map((r) => r.getAttribute("aria-label"))).toEqual(["Tomato — Early blight: 62.0%", "Tomato — Late blight: 21.0%", "All other 34 classes combined: 17.0%"]);
    expect(rows[0].querySelector(".probchart__fill").style.width).toBe("62%");
    expect(rows[1].querySelector(".probchart__fill").style.width).toBe("21%");
    expect(screen.getByText("Show these values as a table")).toBeInTheDocument();
  });
  it("draws nothing for no data", () => {
    const { container } = render(<><ProbabilityChart items={[]} /><Donut segments={[{ key: "a", label: "A", value: 0, color: "red" }]} /><Histogram bins={[{ from: 0, to: 0.1, confirmed: 0, other: 0 }]} /><TimeSeries points={[]} /></>);
    expect(container).toBeEmptyDOMElement();
  });
  it("donut, stacked bars and time series carry the exact counts as text", () => {
    render(<><Donut segments={[{ key: "h", label: "Healthy", value: 3, color: "green" }, { key: "d", label: "Disease", value: 1, color: "amber" }]} />
      <StackedBars rows={[{ key: "t", label: "Tomato", confirmed: 2, unconfirmed: 1, total: 3 }]} />
      <TimeSeries points={[{ date: "2026-11-01", count: 1, cumulative: 1 }, { date: "2026-11-02", count: 0, cumulative: 1 }, { date: "2026-11-03", count: 2, cumulative: 3 }]} granularity="day" mode="cumulative" /></>);
    expect(screen.getByTestId("donut")).toHaveTextContent("Healthy3");
    expect(screen.getByLabelText("Tomato: 2 confirmed, 1 not confirmed")).toBeInTheDocument();
    expect(screen.getByTestId("timeseries").querySelector("svg").getAttribute("aria-label")).toMatch(/3 in 3 days/);
  });
  it("a live result without the class distribution falls back to the stored per-model top-3 and says so; with none it says there is nothing", () => {
    const live = liveProbabilities({ models: [{ key: "vit", label: "ViT-B/16", top3: [{ raw_label: "A___b", plant: "A", disease: "b", calibrated_score: 0.8 }] }] });
    expect(live.source).toBe("model_top3_only");
    render(<CandidateChart probabilities={live} />);
    expect(screen.getByTestId("model-chart-vit")).toHaveTextContent("A — b");
    expect(liveProbabilities({}).available).toBe(false);
  });
});

describe("individual reports and analytics (integration with a mocked API)", () => {
  const withUser = (extra = []) => mockFetch([ME_USER, ...extra]);
  const report = (id, over = {}) => ({
    id, created_at: 1700000000, crop: "Tomato", disease: "Early blight", raw_label: "Tomato___Early_blight", is_healthy: false, status: "CONFIRMED", filename: "leaf.jpg", processing_ms: 300, analysis_id: "a",
    tier: { key: "CONFIRMED", label: "Confirmed", headline: "Plantify confirms this result.", meaning: "m", kind: "ok", confirmation_threshold: 0.9, probable_threshold: 0.6 }, confidence: 0.93, confidence_meaning: "the system's score for this result; not accuracy and not severity",
    image: { retained: false, url: null },
    probabilities: { available: true, source: "decision_distribution", basis: "fused", n_classes: 36, other_probability: 0.02, meaning: "softmax probabilities",
      items: [{ raw_label: "Tomato___Early_blight", crop: "Tomato", disease: "Early blight", probability: 0.93, label: "Tomato — Early blight" }, { raw_label: "Tomato___Late_blight", crop: "Tomato", disease: "Late blight", probability: 0.05, label: "Tomato — Late blight" }],
      by_model: [{ key: "vit", label: "ViT-B/16", basis: "b", items: [{ raw_label: "Tomato___Early_blight", label: "Tomato — Early blight", probability: 0.95 }] }] },
    model_outputs: [{ key: "vit", label: "ViT-B/16", predicted_label: "Tomato___Early_blight", predicted: "Tomato — Early blight", confidence: 0.99, calibrated_confidence: 0.95, agrees_with_decision: true }],
    fusion: { weights: { vit: 0.7, mobilenetv2: 0.3 }, fused_confidence: 0.93, threshold: 0.9, models_disagree: false }, verification: { summary: "ok", reasons: [] },
    next_steps: { kind: "confirmed", items: [{ title: "Prevention", text: "- Rotate crops", origin: "knowledge base", source: "kb/x.md" }], note: "Always follow the label." },
    disease_info: { available: true, kind: "disease_page", button_label: "Read more about this disease", crop: "Tomato", disease: "Early blight", is_healthy: false, note: "n",
      primary: { url: "https://extension.umd.edu/resource/early-blight-tomatoes", source: "University of Maryland Extension", verification: "listed" }, alternatives: [] }, ...over,
  });

  it("each saved detection opens its own report: photo status, chart of real probabilities, model output, next steps and the disease link", async () => {
    withUser([["GET", "/api/me/predictions/p1/report", okData(report("p1"))]]);
    renderRoot("/history/p1");
    expect(await screen.findByTestId("detection-report")).toHaveAttribute("data-report-id", "p1");
    expect(screen.getByRole("heading", { level: 1, name: "Early blight" })).toBeInTheDocument();
    expect(screen.getByText("No photograph stored")).toBeInTheDocument();
    const chart = screen.getByTestId("probability-chart");
    expect(within(chart).getByLabelText("Tomato — Early blight: 93.0%")).toBeInTheDocument();
    expect(within(chart).getByLabelText("Tomato — Late blight: 5.0%")).toBeInTheDocument();
    expect(screen.getByTestId("model-output-table")).toHaveTextContent("ViT-B/16");
    expect(screen.getByText("Recommended next steps")).toBeInTheDocument();
    expect(screen.getByTestId("disease-info-link")).toHaveAttribute("target", "_blank");
  });

  it("two detections give two separate reports (never merged into one chart)", async () => {
    withUser([["GET", "/api/me/predictions/a1/report", okData(report("a1"))], ["GET", "/api/me/predictions/b2/report", okData(report("b2", { crop: "Apple", disease: "healthy", is_healthy: true, raw_label: "Apple___healthy", probabilities: { available: false, items: [], by_model: [], meaning: "none" } }))]]);
    const first = renderRoot("/history/a1");
    expect(await screen.findByRole("heading", { level: 1, name: "Early blight" })).toBeInTheDocument();
    first.unmount();
    renderRoot("/history/b2");
    expect(await screen.findByRole("heading", { level: 1, name: "Apple — healthy" })).toBeInTheDocument();
    expect(screen.queryByTestId("probability-chart")).toBeNull();
    expect(screen.getByTestId("no-probabilities")).toBeInTheDocument();
  });

  it("analytics: draws charts from the server's real aggregates, passes the date range and time zone, and links every detection to its report", async () => {
    const data = { range: { from: "2026-10-21", to: "2026-11-19", days: 30 }, total: 4, all_time_total: 4, first_detection_at: 1, has_data: true,
      timeline: { granularity: "day", points: [{ date: "2026-11-18", count: 3, cumulative: 3 }, { date: "2026-11-19", count: 1, cumulative: 4 }] },
      outcomes: { healthy: 1, disease: 2, not_confirmed: 1, unsuitable: 0 }, tiers: { CONFIRMED: 3, UNCERTAIN: 1 },
      crops: [{ crop: "Tomato", confirmed: 2, unconfirmed: 1, total: 3 }, { crop: "Apple", confirmed: 1, unconfirmed: 0, total: 1 }],
      diseases: [{ raw_label: "Tomato___Early_blight", crop: "Tomato", disease: "Early blight", confirmed: 2, unconfirmed: 1, total: 3 }],
      confidence: { bins: Array.from({ length: 10 }, (_, i) => ({ from: i / 10, to: (i + 1) / 10, confirmed: i === 9 ? 3 : 0, other: i === 6 ? 1 : 0 })), n: 4, mean: 0.88, median: 0.93, min: 0.61, max: 0.99, meaning: "m" },
      recent: [{ id: "p9", created_at: 1763500000, crop: "Tomato", disease: "Early blight", is_healthy: false, tier: "CONFIRMED", fused_confidence: 0.97 }], definitions: {}, source: "your own saved detection records (database); nothing here is estimated" };
    const f = withUser([["GET", "/api/me/analytics", okData(data)]]);
    renderRoot("/analytics");
    expect(await screen.findByTestId("donut")).toHaveTextContent("Disease (confirmed)2");
    expect(screen.getByTestId("timeseries")).toBeInTheDocument();
    expect(screen.getByTestId("histogram")).toBeInTheDocument();
    expect(screen.getAllByTestId("stackbars").length).toBe(2);
    expect(screen.getByRole("link", { name: "Open report" })).toHaveAttribute("href", "/history/p9");
    const url = f.calls.find((c) => c.url.includes("/api/me/analytics")).url;
    expect(url).toMatch(/from=\d{4}-\d{2}-\d{2}/);
    expect(url).toMatch(/to=\d{4}-\d{2}-\d{2}/);
    expect(url).toMatch(/tz=-?\d+/);
    fireEvent.click(screen.getByRole("button", { name: "7 days" }));
    await waitFor(() => expect(f.calls.filter((c) => c.url.includes("/api/me/analytics")).length).toBeGreaterThan(1));
  });

  it("analytics with no history shows a clean empty state and no chart", async () => {
    withUser([["GET", "/api/me/analytics", okData({ range: { from: "a", to: "b", days: 30 }, total: 0, all_time_total: 0, has_data: false, timeline: { granularity: "day", points: [] }, outcomes: { healthy: 0, disease: 0, not_confirmed: 0, unsuitable: 0 }, tiers: {}, crops: [], diseases: [],
      confidence: { bins: [], n: 0 }, recent: [] })]]);
    renderRoot("/analytics");
    expect(await screen.findByText("No detections to chart yet")).toBeInTheDocument();
    expect(screen.queryByTestId("donut")).toBeNull();
    expect(screen.queryByTestId("timeseries")).toBeNull();
  });

  it("analytics: an empty range for a user who has history says so and points to a wider range", async () => {
    withUser([["GET", "/api/me/analytics", okData({ range: { from: "a", to: "b", days: 7 }, total: 0, all_time_total: 12, has_data: false, timeline: { granularity: "day", points: [] }, outcomes: {}, tiers: {}, crops: [], diseases: [], confidence: { bins: [], n: 0 }, recent: [] })]]);
    renderRoot("/analytics");
    expect(await screen.findByText("No detections in this date range")).toBeInTheDocument();
    expect(screen.getByText(/You have 12 saved detections in total/)).toBeInTheDocument();
  });
});

describe("assistant answers show their origin, safe in-app actions and a downloadable report", () => {
  it("labels a data answer, renders only in-app action links, and offers the report as a download", async () => {
    mockFetch([ME_USER,
      ["GET", "/api/chatbot/suggestions", okData({ crops: [], example_questions: [], groups: [{ title: "Plant diseases", questions: ["Q1?"] }, { title: "My Plantify data (sign in)", questions: ["How many plants have I analysed?"] }] })],
      ["GET", "/api/me/conversations", okData({ items: [], total: 0 })],
      ["POST", "/api/me/conversations/c1/messages", okData({ reply: { question: "q", answer: "You have **3 saved detections**.", grounded: true, answer_type: "user_data", category: "personal", sources: [], notes: [], follow_ups: [],
        evidence: { level: "user_data", label: "Your Plantify records", meaning: "Taken from your own saved profile and detections." }, data_source: "Your saved Plantify records (profile and detection history)",
        actions: [{ label: "Open my analytics", to: "/analytics" }, { label: "evil", to: "https://evil.example/" }, { label: "evil2", to: "//evil.example" }], document: { filename: "r.md", text: "# r" } }, conversation: { id: "c1", title: "t" } })],
      ["POST", "/api/me/conversations", () => okData({ id: "c1", title: "New conversation", messages: [] }, 201)]]);
    renderRoot("/assistant");
    expect(await screen.findByText("How many plants have I analysed?")).toBeInTheDocument();     // the signed-in suggestion group is offered
    fireEvent.change(await screen.findByLabelText("Your question"), { target: { value: "How many plants have I analysed?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByTestId("evidence-badge")).toHaveTextContent("Your Plantify records");
    const actions = screen.getByTestId("reply-actions");
    expect(within(actions).getAllByRole("link").map((a) => a.getAttribute("href"))).toEqual(["/analytics"]);
    expect(screen.getByRole("button", { name: /Download this report/ })).toBeInTheDocument();
  });
});
