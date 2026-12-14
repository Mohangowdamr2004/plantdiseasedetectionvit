// Image-validation states in the UI: every state is visually distinct, a rejected / uncertain image never shows a disease label,
// confidence, treatment or heat-map, and the not-validated / unreadable-file paths are explicit.
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App.jsx";
import { RejectedResult, STATE_META, StateBadge, ValidationBanner } from "../components/ValidationPanels.jsx";

const ok = (data) => Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, data }) });
const renderAt = (path) => render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>);

const CHECKS = {
  readable: { passed: true },
  quality: { passed: true, failures: [], min_side: 256, min_side_threshold: 128, sharpness: 120.5, sharpness_threshold: 20 },
  plant_presence: { performed: true, passed: true, plant_prob: 0.95, leaf_prob: 0.8, plant_threshold: 0.5, leaf_threshold: 0.4 },
  domain: { method: "maha@0.1", score: -3000, threshold: -3800, passed: true },
  uncertainty: { passed: true, calibrated_confidence: 0.99, threshold: 0.9, temperature: 0.54 },
};
const LIMITS = ["Classification confidence, out-of-distribution (OOD) checks and disease severity are three different things."];
const GUIDANCE = (state, title, why) => ({
  state, title, why, request: "Please submit a clear photograph of a single leaf from a supported crop (see the list below).",
  capture_guidance: { origin: "system_guidance", source: { document: "backend/guidance/image_capture.md", title: "Photographing a leaf for Plantify" },
    note: "System guidance: Plantify's input requirements and general photography advice. It is not agronomic advice.",
    sections: [{ section: "How to take a suitable photo", text: "- Photograph one leaf and let it fill most of the frame." }] },
  supported_crops: [{ crop: "Tomato", conditions: ["Late Blight", "Early Blight"], healthy_class: true, documents: [] }, { crop: "Apple", conditions: ["Cedar Apple Rust"], healthy_class: true, documents: [] }],
  supported_crops_source: "legacy_flask_app/knowledge_base/ (36 documents)", limitations: LIMITS,
});
const rejected = (state, title, why, extra = {}) => ({
  model: { key: "vit", label: "ViT-B/16", role: "primary" }, inference_ms: 20, device: "cpu", prediction: null, top_k: [], candidates: [], low_confidence: null,
  recommendation: null, structured_guidance: null, comparison: null, explanation: null,
  validation: { performed: true, state, accepted: false, reason: "x", message: why, checks: CHECKS, limitations: LIMITS },
  guidance: GUIDANCE(state, title, why), disclaimer: "No diagnosis is given for this image. This is not a statement that the plant is healthy or diseased.", ...extra,
});
const accepted = (state, disease, healthy) => ({
  model: { key: "vit", label: "ViT-B/16", role: "primary" }, inference_ms: 20, device: "cpu", low_confidence: false, confidence_threshold: 0.6,
  prediction: { raw_label: "Tomato___Late_blight", plant: "Tomato", disease, is_healthy: healthy, confidence: 0.91 },
  top_k: [{ raw_label: "Tomato___Late_blight", plant: "Tomato", disease, confidence: 0.91 }],
  confidence_label: "Prediction confidence: 91.0%", confidence_note: "Prediction confidence represents the model's score for its predicted class. It does not indicate the percentage of the leaf or plant affected by disease.",
  recommendation: { available: false }, structured_guidance: null, comparison: null, explanation: null, disclaimer: "x",
  validation: { performed: true, state, accepted: true, reason: "accepted", message: "The image passed the validation checks ... This does not make the diagnosis certain, and it says nothing about severity.",
    checks: CHECKS, limitations: LIMITS },
});

beforeEach(() => { vi.restoreAllMocks(); sessionStorage.clear(); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("response states are visually and textually distinct", () => {
  it("defines all eight required states", () => {
    expect(Object.keys(STATE_META).sort()).toEqual(["HEALTHY_PREDICTION", "LOW_QUALITY_IMAGE", "NON_PLANT_IMAGE", "OUT_OF_DISTRIBUTION", "SUPPORTED_PREDICTION",
      "UNCERTAIN_PREDICTION", "UNSUPPORTED_CROP", "VALIDATION_ERROR"]);
  });

  it("every state renders its own label and data attribute", () => {
    const labels = new Set();
    for (const state of Object.keys(STATE_META)) {
      const { container, unmount } = render(<StateBadge state={state} />);
      const el = container.querySelector(`[data-state="${state}"]`);
      expect(el).not.toBeNull();
      labels.add(el.textContent);
      unmount();
    }
    expect(labels.size).toBe(8);
  });

  it("only the two accepted states are marked as diagnoses", () => {
    expect(Object.entries(STATE_META).filter(([, m]) => m.diagnosis).map(([k]) => k).sort()).toEqual(["HEALTHY_PREDICTION", "SUPPORTED_PREDICTION"]);
  });
});

describe("rejected / uncertain images show no diagnosis", () => {
  const CASES = [
    ["LOW_QUALITY_IMAGE", "Image quality too low", "The photograph is too small or too blurred for a reliable analysis"],
    ["NON_PLANT_IMAGE", "No plant detected", "most likely does not show a plant"],
    ["UNSUPPORTED_CROP", "Not a supported crop or photo style", "may be a crop Plantify does not cover"],
    ["OUT_OF_DISTRIBUTION", "Image outside what Plantify was trained on", "does not resemble the single-leaf photographs"],
    ["UNCERTAIN_PREDICTION", "Prediction too uncertain to confirm", "candidates below are NOT confirmed"],
  ];

  it.each(CASES)("%s: title, explanation, request, guidance, no disease / confidence / treatment", (state, title, why) => {
    sessionStorage.setItem("plantify:last", JSON.stringify(rejected(state, title, why)));
    const { container } = renderAt("/results");
    expect(screen.getByRole("heading", { level: 1, name: title })).toBeInTheDocument();
    expect(container.querySelector(`[data-state="${state}"]`)).not.toBeNull();
    expect(screen.getAllByText(/No diagnosis is given for this image\./).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/not a statement that the plant is healthy or diseased/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(new RegExp(why.slice(0, 40))).length).toBeGreaterThan(0);
    expect(screen.getByText(/Please submit a clear photograph of a single leaf/)).toBeInTheDocument();
    expect(screen.getByText("How to take a photo Plantify can analyse")).toBeInTheDocument();
    expect(screen.getByText(/Supported crops and conditions \(2 crops\)/)).toBeInTheDocument();
    expect(screen.getByText(/Photographing a leaf for Plantify|backend\/guidance\/image_capture\.md/)).toBeInTheDocument();
    // nothing that looks like a confirmed result
    const text = container.textContent;
    expect(text).not.toMatch(/Prediction confidence:/);
    expect(text).not.toMatch(/Treatment options|Possible causes|Healthy vs diseased comparison|Where the model looked|Disease detected/);
    expect(container.querySelector(".confbar")).toBeNull();
    expect(screen.getByRole("link", { name: "Take another photo" })).toHaveAttribute("href", "/capture");
    expect(screen.getByRole("link", { name: "Upload another photo" })).toHaveAttribute("href", "/detect");
  });

  it("technical details expose the numbers behind the decision", () => {
    sessionStorage.setItem("plantify:last", JSON.stringify(rejected("OUT_OF_DISTRIBUTION", "Image outside what Plantify was trained on", "x")));
    const { container } = renderAt("/results");
    const details = container.querySelector("details.vdetails");
    expect(details).not.toBeNull();
    expect(details.textContent).toMatch(/shorter side 256px \(min 128px\)/);
    expect(details.textContent).toMatch(/maha@0\.1 score -3000\.00 \(min -3800\.00\)/);
    expect(details.textContent).toMatch(/not hand-picked/);
  });

  it("explains the difference between confidence, OOD checks and severity", () => {
    sessionStorage.setItem("plantify:last", JSON.stringify(rejected("NON_PLANT_IMAGE", "No plant detected", "x")));
    renderAt("/results");
    expect(screen.getByText(/three different things/)).toBeInTheDocument();
  });

  it("uncertain: candidates are labelled 'not confirmed' and compared with knowledge-base text only", () => {
    const r = rejected("UNCERTAIN_PREDICTION", "Prediction too uncertain to confirm", "x", {
      candidates: [{ raw_label: "Tomato___Early_blight", plant: "Tomato", disease: "Early blight", calibrated_score: 0.55, confirmed: false },
        { raw_label: "Tomato___Late_blight", plant: "Tomato", disease: "Late blight", calibrated_score: 0.4, confirmed: false }],
    });
    r.guidance.candidate_comparison = [{ raw_label: "Tomato___Early_blight", plant: "Tomato", disease: "Early blight", confirmed: false, calibrated_score: 0.55,
      distinguishing_features: { available: true, text: "Early blight has ringed target-spot lesions.", source: { document: "legacy_flask_app/knowledge_base/tomato/early_blight.md", section: "Distinguishing Features" } } }];
    sessionStorage.setItem("plantify:last", JSON.stringify(r));
    renderAt("/results");
    expect(screen.getByText("not confirmed")).toBeInTheDocument();
    expect(screen.getByText(/Tomato — Early blight/, { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByText("Early blight has ringed target-spot lesions.")).toBeInTheDocument();
    expect(screen.getByText(/early_blight\.md › Distinguishing Features/)).toBeInTheDocument();
  });

  it("the photo the user submitted is shown so they know which image was declined", () => {
    render(<MemoryRouter><RejectedResult result={rejected("NON_PLANT_IMAGE", "No plant detected", "x")} photo="data:image/jpeg;base64,AAAA" /></MemoryRouter>);
    expect(screen.getByAltText("Your uploaded photo")).toHaveAttribute("src", "data:image/jpeg;base64,AAAA");
  });
});

describe("accepted and not-validated predictions", () => {
  it.each([["SUPPORTED_PREDICTION", "Late blight", false, "Validated — disease predicted"], ["HEALTHY_PREDICTION", "Healthy", true, "Validated — healthy predicted"]])(
    "%s shows the validated banner and the normal result", (state, disease, healthy, label) => {
      sessionStorage.setItem("plantify:last", JSON.stringify(accepted(state, disease, healthy)));
      renderAt("/results");
      expect(screen.getByText(label)).toBeInTheDocument();
      expect(screen.getByText("Image validated")).toBeInTheDocument();
      expect(screen.getByText("Prediction confidence: 91.0%")).toBeInTheDocument();
      expect(screen.getByText(/does not make the diagnosis certain/)).toBeInTheDocument();
    });

  it("a prediction made without validation is explicitly marked unverified", () => {
    const r = accepted("SUPPORTED_PREDICTION", "Late blight", false);
    r.validation = { performed: false, state: null, accepted: null, reason: "this checkpoint is not the one the validation detectors were fitted for",
      message: "This image was NOT validated, so the prediction below is unverified: it may come from a photograph that is not a supported leaf.", limitations: LIMITS };
    sessionStorage.setItem("plantify:last", JSON.stringify(r));
    renderAt("/results");
    expect(screen.getByText("Image not validated")).toBeInTheDocument();
    expect(screen.getByText(/NOT validated/)).toBeInTheDocument();
    expect(screen.queryByText("Image validated")).toBeNull();
  });

  it("ValidationBanner renders nothing for an old payload without a validation object", () => {
    const { container } = render(<ValidationBanner validation={undefined} />);
    expect(container.textContent).toBe("");
  });
});

describe("unreadable file (VALIDATION_ERROR) on the Detect page", () => {
  it("shows 'Image could not be read' and asks for a clear photograph", async () => {
    URL.createObjectURL = vi.fn(() => "blob:x");
    URL.revokeObjectURL = vi.fn();
    const models = { default: "vit", models: [{ key: "vit", label: "ViT-B/16", role: "primary", kind: "vit", available: true, description: "d" }] };
    vi.stubGlobal("fetch", vi.fn((url) => String(url).includes("/api/models") ? ok(models) : Promise.resolve({
      ok: false, status: 400, json: () => Promise.resolve({ success: false, error: { code: "invalid_image", message: "This file is not a valid image (corrupt or not an image).",
        details: { state: "VALIDATION_ERROR", guidance: GUIDANCE("VALIDATION_ERROR", "Image could not be read", "x") } } }) })));
    renderAt("/detect");
    fireEvent.change(await screen.findByLabelText("Leaf image"), { target: { files: [new File(["x"], "leaf.jpg", { type: "image/jpeg" })] } });
    await waitFor(() => expect(screen.getByRole("button", { name: "Analyse leaf" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Analyse leaf" }));
    expect(await screen.findByText("Image could not be read")).toBeInTheDocument();
    expect(screen.getByText(/not a valid image/)).toBeInTheDocument();
    expect(screen.getByText(/Please submit a clear photograph of a single leaf/)).toBeInTheDocument();
  });
});

describe("assistant opened from a rejected image", () => {
  it("asks the photo-requirements question automatically", async () => {
    const f = vi.fn((url, init) => String(url).includes("/api/chatbot/ask")
      ? ok({ question: "q", answer: "**Photographing a leaf for Plantify — How to take a suitable photo**\n- Photograph one leaf", answer_type: "knowledge_base", grounded: true, source_type: "system_guidance",
          sources: [{ document: "backend/guidance/image_capture.md", title: "Photographing a leaf for Plantify", section: "How to take a suitable photo" }], notes: [], scope: {}, understanding: {} })
      : ok({ crops: [], example_questions: [] }));
    vi.stubGlobal("fetch", f);
    render(<MemoryRouter initialEntries={[{ pathname: "/assistant", state: { initialQuestion: "How should I take a photo of a leaf?" } }]}><App /></MemoryRouter>);
    await waitFor(() => expect(f.mock.calls.some(([u]) => String(u).includes("/api/chatbot/ask"))).toBe(true));
    const body = JSON.parse(f.mock.calls.find(([u]) => String(u).includes("/api/chatbot/ask"))[1].body);
    expect(body.question).toBe("How should I take a photo of a leaf?");
  });
});
