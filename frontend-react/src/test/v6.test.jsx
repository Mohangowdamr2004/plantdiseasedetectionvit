// V6 UI: photo-quality feedback, staged progress, two-model comparison with fusion, assistant follow-ups / conflicts / evidence.
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App.jsx";
import { ModelComparison } from "../components/AnalysisPanels.jsx";
import { PredictionProgress, QualityAdvicePanel } from "../components/QualityPanel.jsx";

const jsonResponse = (body, status = 200) => Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body) });
const renderAt = (path) => render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>);
beforeEach(() => { vi.restoreAllMocks(); });

const ADVICE = {
  summary: "This photo cannot be analysed reliably as it is.", ok_to_predict: false, limits: "These checks measure the photograph, not the plant.",
  blocking: [{ code: "blurry", level: "blocking", what: "The photo looks out of focus or blurred.", how: "Hold the phone steady and tap the leaf to focus." }],
  warnings: [{ code: "sharpness_hi", level: "warning", what: "The photo looks unusually grainy.", how: "Turn off HDR.", evidence: "In development testing, photos like this were right 63% of the time versus 79% for other photos." }],
  tips: [{ code: "overexposed_fraction_hi", level: "tip", what: "Large parts are washed-out white.", how: "Tilt the leaf to avoid glare.", evidence: "General photography tip; not found to reduce accuracy." }],
};

describe("photo-quality advice", () => {
  it("keeps problems, measured warnings and general tips visibly apart and says how to fix each", () => {
    render(<QualityAdvicePanel advice={ADVICE} />);
    expect(screen.getByText("This photo cannot be analysed reliably as it is.")).toBeInTheDocument();
    expect(screen.getByText("Problem")).toBeInTheDocument();
    expect(screen.getByText(/Hold the phone steady/)).toBeInTheDocument();
    expect(screen.getByText("Worth fixing")).toBeInTheDocument();
    expect(screen.getByText(/right 63% of the time versus 79%/)).toBeInTheDocument();
    expect(screen.getByText(/General photo tips \(1\)/)).toBeInTheDocument();            // tips are collapsed and never presented as problems
    expect(screen.getByRole("status")).toHaveAttribute("aria-live", "polite");
  });

  it("says so plainly when nothing is wrong and renders nothing without advice", () => {
    const { container, rerender } = render(<QualityAdvicePanel advice={{ summary: "The photo passes the basic checks.", blocking: [], warnings: [], tips: [], limits: "L" }} />);
    expect(screen.getByText(/No problems found/)).toBeInTheDocument();
    rerender(<QualityAdvicePanel advice={null} />);
    expect(container.firstChild).toBeNull();
  });

  it("shows staged progress only while a request is running", () => {
    const { rerender, container } = render(<PredictionProgress active={false} mode="evidence" />);
    expect(container.firstChild).toBeNull();
    rerender(<PredictionProgress active mode="evidence" />);
    expect(screen.getByTestId("prediction-progress")).toBeInTheDocument();
    expect(screen.getByText(/Running ViT-B\/16 and MobileNetV2/)).toBeInTheDocument();
    expect(screen.getByText(/Looking up the knowledge-base evidence/)).toBeInTheDocument();
  });
});

const M = (key, label, pred, conf, agrees, met) => ({
  key, label, predicted_crop: "Tomato", predicted_disease: pred.split("___")[1].replace(/_/g, " "), predicted_label: pred, confidence: conf, calibrated_confidence: conf, agrees_with_primary: agrees,
  held_out_test_accuracy: null, version: "v3", checkpoint_sha256: "ab".repeat(32), per_class_scores: { [pred]: conf }, score_meaning: "m", own_confidence_rule: { threshold: 0.96, met },
});

describe("two-model comparison with the validated fusion", () => {
  const models = [M("vit_rw_v3", "ViT-B/16 (real-world v3)", "Tomato___Late_blight", 0.9, true, false), M("mobilenetv2_rw_v3", "MobileNetV2 (real-world v3)", "Tomato___Early_blight", 0.7, false, false)];
  const fusion = { enabled: true, weights: { vit_rw_v3: 0.7, mobilenetv2_rw_v3: 0.3 }, fused_confidence: 0.81, threshold: 0.9514, candidate: "Tomato___Late_blight",
    individual_predictions: { vit_rw_v3: "Tomato___Late_blight", mobilenetv2_rw_v3: "Tomato___Early_blight" }, models_disagree: true };

  it("states the disagreement, both predicted classes, the fused confidence against its threshold, and that the evidence is development data", () => {
    render(<ModelComparison models={models} primary="vit_rw_v3" fusion={fusion} />);
    const box = screen.getByTestId("fusion-summary");
    expect(box).toHaveTextContent("The two models predict different classes.");
    expect(box).toHaveTextContent(/Late blight/);
    expect(box).toHaveTextContent(/Early blight/);
    expect(box).toHaveTextContent(/not either model's own score/);          // V7 master pass: the fused figure is printed once (confidence meter); the summary explains what it is
    expect(box).toHaveTextContent(/Tomato — Late blight/);
    expect(box).not.toHaveTextContent(/81\.0%/);
    expect(box).toHaveTextContent(/not an independent test/);
    expect(screen.getByTestId("model-comparison").querySelectorAll("table")[0].querySelectorAll("tbody tr").length).toBe(2);   // model table only (the checkpoint-details table has its own rows)
    expect(screen.getByText("primary")).toBeInTheDocument();
    expect(screen.getAllByText(/not met/).length).toBe(2);
  });

  it("says when both models agree and works without a fusion block (older responses)", () => {
    const agree = { ...fusion, models_disagree: false, individual_predictions: { vit_rw_v3: "Tomato___Late_blight", mobilenetv2_rw_v3: "Tomato___Late_blight" } };
    const { rerender } = render(<ModelComparison models={models} primary="vit_rw_v3" fusion={agree} />);
    expect(screen.getByTestId("fusion-summary")).toHaveTextContent("Both models predict the same class.");
    rerender(<ModelComparison models={models} primary="vit_rw_v3" />);
    expect(screen.queryByTestId("fusion-summary")).toBeNull();
  });
});

describe("Detect page pre-flight photo check", () => {
  it("checks the chosen photo with /api/image/quality and shows the advice before analysing; a failing check never blocks the page", async () => {
    const calls = [];
    vi.stubGlobal("URL", { ...URL, createObjectURL: () => "blob:x", revokeObjectURL: () => {} });
    vi.stubGlobal("fetch", vi.fn((url) => {
      calls.push(String(url));
      if (String(url).includes("/api/image/quality")) return jsonResponse({ success: true, data: ADVICE });
      if (String(url).includes("/api/models")) return jsonResponse({ success: true, data: { default: "vit_rw_v3", models: [{ key: "vit_rw_v3", label: "ViT-B/16", available: true, description: "d", kind: "vit", role: "real_world", workflow_role: "primary" }] } });
      return jsonResponse({ success: true, data: { image_aware_analysis: { available: false } } });
    }));
    renderAt("/detect");
    const input = await waitFor(() => { const i = document.querySelector("input[type=file]"); expect(i).not.toBeNull(); return i; });
    fireEvent.change(input, { target: { files: [new File([new Uint8Array(2000)], "leaf.jpg", { type: "image/jpeg" })] } });
    await waitFor(() => expect(screen.getByTestId("quality-advice")).toBeInTheDocument());
    expect(screen.getByText(/Hold the phone steady/)).toBeInTheDocument();
    expect(calls.some((c) => c.includes("/api/image/quality"))).toBe(true);
    expect(screen.getByRole("button", { name: /Analyse leaf/ })).not.toBeDisabled();          // advice is advisory: the user can still submit
  });
});

describe("assistant: follow-ups, source conflicts and traceable evidence", () => {
  it("shows follow-up questions, a source-conflict note and the ranked evidence with recorded external pages", async () => {
    vi.stubGlobal("fetch", vi.fn((url) => {
      if (String(url).includes("/api/chatbot/suggestions")) return jsonResponse({ success: true, data: { example_questions: [], crops: ["tomato"] } });
      return jsonResponse({ success: true, data: {
        question: "q", grounded: true, answer: "**Potato — Early Blight — Prevention**\nRotate for at least two years.", answer_type: "knowledge_base", notes: [], understanding: { intent: "Prevention", method: "keyword" },
        sources: [{ title: "Potato — Early Blight", section: "Prevention", document: "legacy_flask_app/knowledge_base/potato/early_blight.md", rank: 1, evidence_id: "kb:potato/early_blight.md#Prevention",
          external_sources: [{ publisher: "University of Wisconsin-Madison Plant Pathology", title: "t", url: "https://vegpath.plantpath.wisc.edu/diseases/potato-early-blight/" }] }],
        conflicts: [{ id: "kbc-1", kb_claim: "rotate away from potato for at least two years", conflict: "extension guidance says 3 years or more", status: "proposed, not applied; not reviewed by an agronomist", evidence: [] }],
        follow_ups: [{ question: "What are the symptoms of potato early blight?", section: "Symptoms" }],
      } });
    }));
    renderAt("/assistant");
    const box = await screen.findByLabelText("Your question");
    fireEvent.change(box, { target: { value: "how long should I rotate potatoes" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    await screen.findByTestId("source-conflict");
    expect(screen.getByTestId("source-conflict")).toHaveTextContent(/Sources differ on this point/);
    expect(screen.getByTestId("source-conflict")).toHaveTextContent(/not reviewed by an agronomist/);
    expect(screen.getByRole("button", { name: "What are the symptoms of potato early blight?" })).toBeInTheDocument();
    expect(screen.getByText(/kb:potato\/early_blight\.md#Prevention/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^University of Wisconsin-Madison Plant Pathology/ })).toHaveAttribute("href", "https://vegpath.plantpath.wisc.edu/diseases/potato-early-blight/");
  });
});
