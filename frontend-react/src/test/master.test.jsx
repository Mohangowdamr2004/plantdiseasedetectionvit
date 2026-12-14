// V7 master pass: tests for the behaviours changed in this pass (terminology, single-place confidence, dashboard data sources, honest progress, history, assistant retry).
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App.jsx";
import { ConfidenceMeter, CurrentEvaluation, ModelComparison } from "../components/AnalysisPanels.jsx";
import { PredictionProgress } from "../components/QualityPanel.jsx";

const ok = (data) => Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, data }) });
const renderAt = (path, state) => render(<MemoryRouter initialEntries={[state ? { pathname: path, state } : path]}><App /></MemoryRouter>);
beforeEach(() => { vi.restoreAllMocks(); sessionStorage.clear(); });
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

const DEV = { value: 0.7649, n_images: 2263, split: "real-world development test set (not independent: it influenced development)", meaning: "m" };
// the real values of the confirmed demo photograph (ViT raw 94.3 %, calibrated 98.7 %, own rule 96.5 %): the pair that looked contradictory before this pass
const vit = { key: "vit_rw_v3", label: "ViT-B/16", predicted_crop: "Strawberry", predicted_disease: "Leaf scorch", predicted_label: "Strawberry___Leaf_scorch", confidence: 0.943, calibrated_confidence: 0.9871,
  agrees_with_primary: true, agrees_with_decision: true, held_out_test_accuracy: DEV, version: "v3", checkpoint_sha256: "ab".repeat(32), per_class_scores: { "Strawberry___Leaf_scorch": 0.943 }, score_meaning: "m",
  own_confidence_rule: { threshold: 0.9648, met: true } };

describe("result-page terminology (Phase 6)", () => {
  it("shows raw and calibrated score side by side, and says the own rule is evaluated on the calibrated score (94.3 % raw vs 96.5 % rule is not a contradiction)", () => {
    render(<ModelComparison models={[vit]} primary="vit_rw_v3" fusion={null} />);
    const row = document.querySelector('tr[data-model="vit_rw_v3"]');
    expect(row).toHaveTextContent("94.3%");
    expect(row).toHaveTextContent("98.7%");
    expect(row).toHaveTextContent(/met \(calibrated score ≥ 96\.5%\)/);
    expect(screen.getByRole("columnheader", { name: /Own confidence rule \(on the calibrated score\)/ })).toBeInTheDocument();
  });

  it("names a development-set accuracy 'Development-set accuracy (not independent)', never 'held-out test accuracy'", () => {
    render(<ModelComparison models={[vit]} primary="vit_rw_v3" fusion={null} />);
    expect(screen.getByRole("columnheader", { name: "Development-set accuracy (not independent)" })).toBeInTheDocument();
    expect(screen.queryByText(/Held-out test accuracy/i)).toBeNull();
    expect(document.querySelector('tr[data-model="vit_rw_v3"]')).toHaveTextContent("2,263 images");
  });

  it("the confidence meter carries the fused value and both thresholds in its accessible name", () => {
    render(<ConfidenceMeter value={0.986} confirm={0.9481} probable={0.5} showValue />);
    expect(screen.getByText("Fused confidence: 98.6%")).toBeInTheDocument();
    const m = screen.getByRole("meter");
    expect(m).toHaveAttribute("aria-valuenow", "98.6");
    expect(m.getAttribute("aria-label")).toMatch(/confirmed from 94\.8%/);
  });

  it("the Models page figures of the current system are labelled development set, not independent", async () => {
    vi.stubGlobal("fetch", vi.fn(() => ok({ available: true, primary_model: "vit_rw_v3", fusion: { measured_development: { set: "v3_dev_test (n=2263; development data, NOT independent)", accuracy_fusion: 0.8025, accuracy_vit_alone: 0.7645,
      confirmed_coverage_with_gates: 0.1613, accuracy_among_confirmed_with_gates: 0.9836, false_confirmed_unsupported_crop_test: 0.0062 } },
      tiers: { measured_development: { share: { CONFIRMED: 0.16, PROBABLE: 0.24, UNCERTAIN: 0.41, UNSUPPORTED: 0.04, UNSUITABLE: 0.15 }, accuracy: { CONFIRMED: 0.98, PROBABLE: 0.88, UNCERTAIN: 0.68, UNSUPPORTED: 0.97, UNSUITABLE: 0.75 } } },
      model_accuracy: { vit_rw_v3: { value: 0.7649 } }, note: "Development-set figures (not independent)." })));
    render(<CurrentEvaluation />);
    const card = await screen.findByTestId("current-evaluation");
    expect(card).toHaveTextContent("80.25%");
    expect(card).toHaveTextContent(/development set — not independent/);
    expect(card).toHaveTextContent(/not an estimate of accuracy on new photographs|NOT independent/i);
  });
});

describe("honest progress", () => {
  it("shows real elapsed seconds and no completion marks or percentages", () => {
    vi.useFakeTimers();
    render(<PredictionProgress active mode="evidence" />);
    expect(screen.getByText(/0 s elapsed/)).toBeInTheDocument();
    act(() => { vi.advanceTimersByTime(7000); });
    expect(screen.getByText(/7 s elapsed/)).toBeInTheDocument();
    const box = screen.getByTestId("prediction-progress");
    expect(box.textContent).not.toMatch(/✓|%/);
    expect(box).toHaveTextContent(/answers once, so a percentage is not available/);
  });
});

describe("dashboard", () => {
  const routes = {
    "/api/models": { default: "vit_rw_v3", models: [{ key: "vit_rw_v3", label: "ViT-B/16 (real-world v3)", available: true, workflow_role: "primary" }, { key: "mobilenetv2_rw_v3", label: "MobileNetV2 (real-world v3)", available: true, workflow_role: "secondary" }] },
    "/api/health": { status: "ok", device: "cuda", uptime_seconds: 120, knowledge_base_documents: 36, image_aware_analysis: { vector_database: "Qdrant (embedded local mode)" } },
    "/api/coverage": { crops: [{ crop: "Apple", conditions: ["Cedar Apple Rust"], has_healthy_class: true }, { crop: "Blueberry", conditions: [], has_healthy_class: true }], n_crops: 2, n_classes: 3, source: "kb" },
    "/api/history": { items: [{ id: 1, created_at: 1700000000, model_key: "analysis:vit_rw_v3", raw_label: "Apple___Cedar_apple_rust", plant: "Apple", disease: "Cedar apple rust", confidence: 0.97, low_confidence: false }], total: 7 },
    "/api/reference/healthy": { crops: [] },
  };
  const stub = () => vi.stubGlobal("fetch", vi.fn((url) => { const k = Object.keys(routes).find((p) => String(url).includes(p)); return k ? ok(routes[k]) : ok({}); }));

  it("takes every figure from the API: crops, classes, saved analyses, model status, recent activity", async () => {
    stub();
    renderAt("/");
    await waitFor(() => expect(screen.getByText("Crops covered")).toBeInTheDocument());
    const kp = within(screen.getByLabelText("Key figures"));
    expect(kp.getByText("2")).toBeInTheDocument();           // n_crops
    expect(kp.getByText("3")).toBeInTheDocument();           // n_classes
    expect(kp.getByText("7")).toBeInTheDocument();           // history.total, not the 1 listed row
    await waitFor(() => expect(screen.getByText("Cedar apple rust")).toBeInTheDocument());
    expect(screen.getAllByText("ready")).toHaveLength(2);
    expect(screen.getByText(/Qdrant \(embedded local mode\)/)).toBeInTheDocument();
    expect(screen.getByText("Crop coverage")).toBeInTheDocument();
  });

  it("states that nothing is monitored live and never shows a figure the API did not provide", async () => {
    vi.stubGlobal("fetch", vi.fn((url) => (String(url).includes("/api/models") ? ok({ default: "x", models: [] }) : Promise.reject(new TypeError("Failed to fetch")))));
    renderAt("/");
    await waitFor(() => expect(screen.getByText("System status")).toBeInTheDocument());
    expect(screen.queryByLabelText("Key figures")).toBeNull();
    expect(screen.queryByText("Crops covered")).toBeNull();
    expect(screen.getByText(/could not be loaded/)).toBeInTheDocument();
  });
});

describe("history", () => {
  it("lists crop, condition, date, status, confidence and model; analyses are 'Confirmed'; the action works from a label alone", async () => {
    const item = (id, key, low) => ({ id, created_at: 1700000000 + id, model_key: key, raw_label: "Tomato___Late_blight", plant: "Tomato", disease: "Late blight", is_healthy: false, confidence: 0.9, low_confidence: low, filename: "leaf.jpg", top_k: [] });
    vi.stubGlobal("fetch", vi.fn((url) => (String(url).includes("/api/models") ? ok({ default: "vit", models: [{ key: "vit", label: "ViT-B/16", role: "primary", available: true }] })
      : ok({ items: [item(3, "analysis:vit_rw_v3", false), item(2, "vit", true), item(1, "vit", false)], total: 3 }))));
    renderAt("/history");
    await waitFor(() => expect(screen.getByText("Confirmed")).toBeInTheDocument());
    for (const h of ["Crop", "Predicted condition", "Date", "Status", "Confidence", "Model", "Action"]) expect(screen.getByRole("columnheader", { name: h })).toBeInTheDocument();
    expect(screen.getByText("Low confidence")).toBeInTheDocument();
    expect(screen.getByText("Single-model prediction")).toBeInTheDocument();
    expect(screen.getByText("Evidence-checked analysis")).toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: "Ask the assistant" })).toHaveLength(3);
    expect(screen.queryByText(/View result/)).toBeNull();           // no fake action: a past result cannot be re-opened because photographs and full results are not stored
  });
});

describe("assistant", () => {
  it("shows a timestamp, takes an unanswered question back out of the conversation on failure, and retrying does not duplicate it", async () => {
    let fail = true;
    vi.stubGlobal("fetch", vi.fn((url, init) => {
      if (String(url).includes("/api/chatbot/suggestions")) return ok({ crops: ["tomato"], example_questions: ["What are the symptoms of tomato late blight?"] });
      if (String(url).includes("/api/chatbot/ask")) return fail ? Promise.reject(new TypeError("Failed to fetch")) : ok({ answer: "**Tomato — Late Blight — Symptoms**\n- dark lesions", grounded: true, sources: [{ title: "Tomato — Late Blight", section: "Symptoms", document: "tomato/late_blight.md" }] });
      return ok({});
    }));
    renderAt("/assistant");
    const input = screen.getByLabelText("Your question");
    fireEvent.change(input, { target: { value: "symptoms of late blight?" } });
    fireEvent.submit(input.closest("form"));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/Backend unavailable/));
    expect(document.querySelectorAll(".msg--user").length).toBe(0);
    expect(screen.getByLabelText("Your question")).toHaveValue("symptoms of late blight?");
    fail = false;
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(document.querySelectorAll(".msg--bot").length).toBe(1));
    expect(document.querySelectorAll(".msg--user").length).toBe(1);
    expect(document.querySelector(".msg--bot .msg__time").textContent).toMatch(/\d/);
    expect(screen.getByText("Sources (1)")).toBeInTheDocument();
  });
});

describe("upload", () => {
  it("offers a working 'Remove image' action and rejects other file types with a message", async () => {
    vi.stubGlobal("fetch", vi.fn(() => ok({ default: "vit", models: [{ key: "vit", label: "ViT-B/16", available: true, description: "d", role: "primary" }] })));
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: () => "blob:x", revokeObjectURL: () => {} }));
    renderAt("/detect");
    const input = document.querySelector("input[type=file]");
    fireEvent.change(input, { target: { files: [new File(["x"], "notes.txt", { type: "text/plain" })] } });
    expect(await screen.findByText(/Please choose a JPG, PNG or WEBP image/)).toBeInTheDocument();
    fireEvent.change(input, { target: { files: [new File(["x"], "leaf.jpg", { type: "image/jpeg" })] } });
    expect(await screen.findByAltText("Selected leaf preview")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Remove image" }));
    expect(screen.queryByAltText("Selected leaf preview")).toBeNull();
  });
});
