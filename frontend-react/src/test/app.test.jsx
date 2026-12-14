import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App.jsx";
import { ApiError, api } from "../api/client.js";
import { ConfidenceBar, RichText } from "../components/widgets.jsx";

const jsonResponse = (body, status = 200) =>
  Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body) });

function renderAt(path) {
  return render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>);
}

beforeEach(() => {
  vi.restoreAllMocks();
});

describe("api client", () => {
  it("unwraps the success envelope", async () => {
    vi.stubGlobal("fetch", vi.fn(() => jsonResponse({ success: true, data: { status: "ok" } })));
    expect(await api.health()).toEqual({ status: "ok" });
  });

  it("turns a server error envelope into ApiError with code and status", async () => {
    vi.stubGlobal("fetch", vi.fn(() => jsonResponse({ success: false, error: { code: "invalid_image", message: "bad image" } }, 400)));
    await expect(api.predict(new File(["x"], "a.jpg"), "vit")).rejects.toMatchObject({ code: "invalid_image", status: 400, message: "bad image" });
  });

  it("reports an unreachable backend as a network error, never as data", async () => {
    vi.stubGlobal("fetch", vi.fn(() => Promise.reject(new TypeError("Failed to fetch"))));
    const err = await api.models().catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.code).toBe("network");
    expect(err.message).toMatch(/backend/i);
  });

  it("sends the client id header and the chosen model", async () => {
    const f = vi.fn(() => jsonResponse({ success: true, data: {} }));
    vi.stubGlobal("fetch", f);
    await api.predict(new File(["x"], "a.jpg"), "cnn");
    const [, init] = f.mock.calls[0];
    expect(init.headers["X-Client-Id"]).toMatch(/^[A-Za-z0-9_-]{8,64}$/);
    expect(init.body.get("model")).toBe("cnn");
  });
});

describe("widgets", () => {
  it("ConfidenceBar exposes the value accessibly", () => {
    render(<ConfidenceBar value={0.873} />);
    expect(screen.getByRole("meter")).toHaveAttribute("aria-valuenow", "87.3");
  });

  it("RichText renders bold and bullets as elements, never as HTML", () => {
    const { container } = render(<RichText text={"**Title**\n- one\n- <img src=x onerror=alert(1)>"} />);
    expect(container.querySelector("strong").textContent).toBe("Title");
    expect(container.querySelectorAll("li")).toHaveLength(2);
    expect(container.querySelector("img")).toBeNull();
  });
});

describe("pages", () => {
  it("shows a clear connection error on Home when the backend is down (no fabricated models)", async () => {
    vi.stubGlobal("fetch", vi.fn(() => Promise.reject(new TypeError("Failed to fetch"))));
    renderAt("/");
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/Backend unavailable/i));
    expect(screen.queryByText(/ready/i)).toBeNull();
  });

  it("lists models from the API and marks untrained ones", async () => {
    vi.stubGlobal("fetch", vi.fn(() => jsonResponse({ success: true, data: { default: "vit", models: [
      { key: "vit", label: "ViT-B/16", available: true, description: "d", role: "primary" },
      { key: "cnn", label: "Custom CNN", available: false, description: "d", role: "comparison", unavailable_reason: "checkpoint not found" },
    ] } })));
    renderAt("/");
    await waitFor(() => expect(screen.getByText("ViT-B/16")).toBeInTheDocument());
    expect(screen.getByText("ready")).toBeInTheDocument();
    expect(screen.getByText("not trained yet")).toBeInTheDocument();
  });

  it("Detect disables unavailable models and requires an image", async () => {
    vi.stubGlobal("fetch", vi.fn(() => jsonResponse({ success: true, data: { default: "vit", models: [
      { key: "vit", label: "ViT-B/16", available: true, description: "d", role: "primary", supports_explanation: true },
      { key: "cnn", label: "Custom CNN", available: false, description: "d", role: "comparison" },
    ] } })));
    renderAt("/detect");
    await waitFor(() => expect(screen.getByLabelText(/Custom CNN/)).toBeDisabled());
    expect(screen.getByRole("button", { name: /Analyse leaf/ })).toBeDisabled();
  });

  it("Results page without a result explains what to do instead of inventing one", () => {
    renderAt("/results");
    expect(screen.getByText("No result to show")).toBeInTheDocument();
  });

  it("Results page renders a stored prediction faithfully", () => {
    sessionStorage.setItem("plantify:last", JSON.stringify({
      model: { key: "vit", label: "ViT-B/16" }, inference_ms: 12.3, device: "cpu", low_confidence: true, confidence_threshold: 0.6,
      prediction: { raw_label: "Tomato___Late_blight", plant: "Tomato", disease: "Late blight", is_healthy: false, confidence: 0.41 },
      top_k: [{ raw_label: "Tomato___Late_blight", plant: "Tomato", disease: "Late blight", confidence: 0.41 }],
      recommendation: { available: true, treatment: "Treat per label.", disclaimer: "Informational only." }, explanation: null, disclaimer: "x",
    }));
    renderAt("/results");
    expect(screen.getByRole("heading", { level: 1, name: "Late blight" })).toBeInTheDocument();
    expect(screen.getByText(/Low prediction confidence/)).toBeInTheDocument();
    expect(screen.getByText("Treat per label.")).toBeInTheDocument();
    expect(screen.getByRole("meter")).toHaveAttribute("aria-valuenow", "41");
  });

  it("Compare page is honest when no model has been evaluated", async () => {
    vi.stubGlobal("fetch", vi.fn(() => jsonResponse({ success: true, data: { available: false, models: [], references: [], unavailable: [], message: "No evaluation report exists yet." } })));
    renderAt("/compare");
    // the comparison page (and recharts) is lazy-loaded, so allow time for the dynamic import
    await waitFor(() => expect(screen.getByText("No evaluated models yet")).toBeInTheDocument(), { timeout: 8000 });
    expect(screen.queryByText(/Accuracy/)).toBeNull();
  });

  it("History shows an empty state", async () => {
    vi.stubGlobal("fetch", vi.fn(() => jsonResponse({ success: true, data: { items: [], total: 0 } })));
    renderAt("/history");
    await waitFor(() => expect(screen.getByText("No predictions yet")).toBeInTheDocument());
  });

  it("Results page labels a third-party reference model prominently", () => {
    sessionStorage.setItem("plantify:last", JSON.stringify({
      model: { key: "vit_legacy", label: "ViT (legacy checkpoint)", role: "reference" }, inference_ms: 30, device: "cpu", low_confidence: false, confidence_threshold: 0.6,
      prediction: { raw_label: "Tomato___Late_blight", plant: "Tomato", disease: "Late blight", is_healthy: false, confidence: 0.99 },
      top_k: [{ raw_label: "Tomato___Late_blight", plant: "Tomato", disease: "Late blight", confidence: 0.99 }],
      recommendation: { available: false }, explanation: null, disclaimer: "x",
    }));
    renderAt("/results");
    expect(screen.getByText("Third-party reference model")).toBeInTheDocument();
  });

  it("Results page does not show the reference banner for a model trained here", () => {
    sessionStorage.setItem("plantify:last", JSON.stringify({
      model: { key: "vit", label: "ViT-B/16", role: "primary" }, inference_ms: 30, device: "cpu", low_confidence: false, confidence_threshold: 0.6,
      prediction: { raw_label: "Tomato___Late_blight", plant: "Tomato", disease: "Late blight", is_healthy: false, confidence: 0.99 },
      top_k: [{ raw_label: "Tomato___Late_blight", plant: "Tomato", disease: "Late blight", confidence: 0.99 }],
      recommendation: { available: false }, explanation: null, disclaimer: "x",
    }));
    renderAt("/results");
    expect(screen.queryByText("Third-party reference model")).toBeNull();
  });

  it("History shows model labels (and marks the reference model), not raw keys", async () => {
    const item = (id, key) => ({ id, created_at: 1700000000 + id, model_key: key, raw_label: "Tomato___Late_blight", plant: "Tomato",
      disease: "Late blight", is_healthy: false, confidence: 0.9, low_confidence: false, filename: "leaf.jpg", top_k: [] });
    vi.stubGlobal("fetch", vi.fn((url) => String(url).includes("/api/models")
      ? jsonResponse({ success: true, data: { default: "vit", models: [
        { key: "vit", label: "ViT-B/16", role: "primary", available: true },
        { key: "vit_legacy", label: "ViT (legacy checkpoint)", role: "reference", available: true }] } })
      : jsonResponse({ success: true, data: { items: [item(2, "vit_legacy"), item(1, "vit")], total: 2 } })));
    renderAt("/history");
    await waitFor(() => expect(screen.getByText("ViT (legacy checkpoint)")).toBeInTheDocument());
    expect(screen.getByText("ViT-B/16")).toBeInTheDocument();
    expect(screen.getByText("reference")).toBeInTheDocument();
  });

  it("Compare page states that results are PlantVillage-only and not field accuracy", async () => {
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} }); // recharts needs it; jsdom has none
    const row = { key: "vit", label: "ViT-B/16", eval_name: "vit_b16_v1", accuracy: 0.9978, macro_precision: 0.9979, macro_recall: 0.9979,
      macro_f1: 0.9979, weighted_f1: 0.9978, parameters: 85826340, model_size_mb: 327.4, latency_cpu_ms: 440.5, latency_gpu_ms: 29.2,
      training_seconds: 9519, epochs_completed: 3, train_images: 44907, provenance: "fine-tuned here", top_confusions: [] };
    vi.stubGlobal("fetch", vi.fn(() => jsonResponse({ success: true, data: { available: true, models: [row], test_split: "split=test",
      references: [{ key: "legacy_vit", label: "Legacy ViT", accuracy: 0.9994, macro_f1: 0.9993, provenance: "REFERENCE ONLY" }], unavailable: [] } })));
    renderAt("/compare");
    await waitFor(() => expect(screen.getByText(/do not measure accuracy on field photographs/i)).toBeInTheDocument(), { timeout: 8000 });
    expect(screen.getByText("Reference models (not trained in this project)")).toBeInTheDocument();
  });

  it("Compare page hides the archived Custom CNN by default and shows it on request (two-model main workflow)", async () => {
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    const mk = (key, label) => ({ key, label, eval_name: key, accuracy: 0.99, macro_precision: 0.99, macro_recall: 0.99, macro_f1: 0.99, weighted_f1: 0.99, parameters: 1e6,
      model_size_mb: 9, latency_cpu_ms: 30, latency_gpu_ms: 9, training_seconds: 100, epochs_completed: 3, train_images: 10, provenance: "x", top_confusions: [] });
    vi.stubGlobal("fetch", vi.fn((url) => (String(url).includes("external-evaluation")
      ? jsonResponse({ success: true, data: { available: false } })        // every endpoint answers with ITS payload (one shared payload crashed the external-evaluation panel)
      : jsonResponse({ success: true, data: { available: true, models: [mk("vit", "ViT-B/16"), mk("mobilenetv2", "MobileNetV2"), mk("cnn", "Custom CNN")],
        test_split: "split=test", references: [], unavailable: [] } }))));
    renderAt("/compare");
    await waitFor(() => expect(screen.getByText(/do not measure accuracy on field photographs/i)).toBeInTheDocument(), { timeout: 8000 });
    expect(document.querySelectorAll("tbody tr strong").length).toBeGreaterThan(0);
    expect(screen.queryAllByText("Custom CNN").length).toBe(0);
    screen.getByLabelText(/archived Custom CNN/i).click();
    await waitFor(() => expect(screen.queryAllByText("Custom CNN").length).toBeGreaterThan(0));
  });
});
