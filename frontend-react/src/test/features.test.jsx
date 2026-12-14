// Reviewer-feature tests: camera permission/capture/retake/stream release, upload, confidence wording, heat-map panel,
// healthy-vs-diseased comparison, structured guidance (missing information), per-model explanation messaging.
// jsdom has no camera, canvas or media playback, so those browser APIs are stubbed here; the REAL camera flow (Chrome's
// fake camera device) is exercised separately by qa/browser_qa.mjs.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App.jsx";
import CameraCapture, { classifyCameraError } from "../components/CameraCapture.jsx";
import { ComparisonPanel, ConfidenceBlock, ExplanationPanel, StructuredGuidance } from "../components/ResultPanels.jsx";

const ok = (data) => Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, data }) });
const CONF_SENTENCE = "Prediction confidence represents the model's score for its predicted class. It does not indicate the percentage of the leaf or plant affected by disease.";

function fakeStream() {
  const track = { stop: vi.fn(), kind: "video" };
  return { track, stream: { getTracks: () => [track] } };
}

function stubCameraEnvironment({ getUserMedia, secure = true } = {}) {
  Object.defineProperty(window, "isSecureContext", { value: secure, configurable: true });
  Object.defineProperty(navigator, "mediaDevices", { value: getUserMedia ? { getUserMedia } : undefined, configurable: true });
  vi.spyOn(HTMLMediaElement.prototype, "play").mockImplementation(() => Promise.resolve());
  Object.defineProperty(HTMLVideoElement.prototype, "videoWidth", { get: () => 640, configurable: true });
  Object.defineProperty(HTMLVideoElement.prototype, "videoHeight", { get: () => 480, configurable: true });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ drawImage: vi.fn() });
  vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation((cb, type) => cb(new Blob(["jpegbytes"], { type })));
  URL.createObjectURL = vi.fn(() => "blob:fake");
  URL.revokeObjectURL = vi.fn();
  vi.stubGlobal("requestAnimationFrame", (fn) => { fn(); return 1; });
}

beforeEach(() => { vi.restoreAllMocks(); sessionStorage.clear(); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("camera: permission, errors, capture, retake, release", () => {
  it("classifies browser camera errors", () => {
    expect(classifyCameraError({ name: "NotAllowedError" })).toBe("denied");
    expect(classifyCameraError({ name: "NotFoundError" })).toBe("not_found");
    expect(classifyCameraError({ name: "NotReadableError" })).toBe("in_use");
    expect(classifyCameraError(new Error("boom"))).toBe("error");
  });

  it("denied permission shows a clear message and offers upload as the alternative", async () => {
    stubCameraEnvironment({ getUserMedia: vi.fn(() => Promise.reject(Object.assign(new Error("denied"), { name: "NotAllowedError" }))) });
    const useUpload = vi.fn();
    render(<CameraCapture onCapture={vi.fn()} onUseUpload={useUpload} />);
    fireEvent.click(screen.getByRole("button", { name: "Start camera" }));
    expect(await screen.findByText(/Camera permission was denied/)).toBeInTheDocument();
    expect(screen.getByText("Camera unavailable")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Upload a photo instead" }));
    expect(useUpload).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
  });

  it("a device without camera support says so immediately", () => {
    stubCameraEnvironment({ getUserMedia: undefined });
    render(<CameraCapture onCapture={vi.fn()} onUseUpload={vi.fn()} />);
    expect(screen.getByText(/does not support camera access/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Start camera" })).toBeNull();
  });

  it("an insecure (non-HTTPS, non-localhost) page explains why the camera is blocked", () => {
    stubCameraEnvironment({ getUserMedia: vi.fn(), secure: false });
    render(<CameraCapture onCapture={vi.fn()} />);
    expect(screen.getByText(/only allow camera access on HTTPS pages or on localhost/)).toBeInTheDocument();
  });

  it.each([["NotFoundError", /No camera was found/], ["NotReadableError", /may be in use by another application/], ["WeirdError", /could not be started/]])(
    "camera error %s is reported without crashing", async (name, text) => {
      stubCameraEnvironment({ getUserMedia: vi.fn(() => Promise.reject(Object.assign(new Error("x"), { name }))) });
      render(<CameraCapture onCapture={vi.fn()} />);
      fireEvent.click(screen.getByRole("button", { name: "Start camera" }));
      expect(await screen.findByText(text)).toBeInTheDocument();
    });

  it("live preview -> capture -> JPEG file -> retake; the camera is released after capture", async () => {
    const { track, stream } = fakeStream();
    const getUserMedia = vi.fn(() => Promise.resolve(stream));
    stubCameraEnvironment({ getUserMedia });
    const onCapture = vi.fn();
    render(<CameraCapture onCapture={onCapture} onClear={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Start camera" }));
    expect(await screen.findByLabelText("Live camera preview")).toBeInTheDocument();      // preview shown
    expect(getUserMedia).toHaveBeenCalledWith(expect.objectContaining({ audio: false, video: expect.any(Object) }));
    fireEvent.click(screen.getByRole("button", { name: "Capture photo" }));
    await waitFor(() => expect(onCapture).toHaveBeenCalledTimes(1));
    const file = onCapture.mock.calls[0][0];
    expect(file).toBeInstanceOf(File);
    expect(file.name).toBe("camera-capture.jpg");
    expect(file.type).toBe("image/jpeg");
    expect(track.stop).toHaveBeenCalled();                                                 // stream released once the photo is taken
    expect(screen.getByAltText("Captured leaf photo")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Retake photo" }));                 // retake restarts the camera
    expect(await screen.findByLabelText("Live camera preview")).toBeInTheDocument();
    expect(getUserMedia).toHaveBeenCalledTimes(2);
  });

  it("stops the camera stream when the user leaves the page (unmount)", async () => {
    const { track, stream } = fakeStream();
    stubCameraEnvironment({ getUserMedia: vi.fn(() => Promise.resolve(stream)) });
    const { unmount } = render(<CameraCapture onCapture={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Start camera" }));
    await screen.findByLabelText("Live camera preview");
    expect(track.stop).not.toHaveBeenCalled();
    unmount();
    expect(track.stop).toHaveBeenCalled();
  });

  it("stops the camera when the page is hidden/closed (pagehide)", async () => {
    const { track, stream } = fakeStream();
    stubCameraEnvironment({ getUserMedia: vi.fn(() => Promise.resolve(stream)) });
    render(<CameraCapture onCapture={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Start camera" }));
    await screen.findByLabelText("Live camera preview");
    act(() => { window.dispatchEvent(new Event("pagehide")); });
    expect(track.stop).toHaveBeenCalled();
  });
});

describe("capture and upload reach the existing prediction API", () => {
  const RESULT = {
    model: { key: "vit", label: "ViT-B/16", role: "primary" }, inference_ms: 12, device: "cpu", low_confidence: false, confidence_threshold: 0.6,
    prediction: { raw_label: "Tomato___Late_blight", plant: "Tomato", disease: "Late blight", is_healthy: false, confidence: 0.938 },
    top_k: [{ raw_label: "Tomato___Late_blight", plant: "Tomato", disease: "Late blight", confidence: 0.938 }],
    confidence_label: "Prediction confidence: 93.8%", confidence_note: CONF_SENTENCE, recommendation: { available: false }, explanation: null,
    comparison: null, structured_guidance: null, disclaimer: "x",
  };
  const MODELS = { default: "vit", models: [{ key: "vit", label: "ViT-B/16", role: "primary", kind: "vit", available: true, description: "d", supports_explanation: true }] };

  function mockApi() {
    const f = vi.fn((url, init) => (String(url).includes("/api/models") ? ok(MODELS) : String(url).includes("/api/disease/predict") ? ok(RESULT) : ok({})));
    vi.stubGlobal("fetch", f);
    return f;
  }
  const renderApp = (path) => render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>);

  it("a captured photo is posted as 'image' to /api/disease/predict and the real result is displayed", async () => {
    const { stream } = fakeStream();
    stubCameraEnvironment({ getUserMedia: vi.fn(() => Promise.resolve(stream)) });
    const f = mockApi();
    renderApp("/capture");
    fireEvent.click(await screen.findByRole("button", { name: "Start camera" }));
    await screen.findByLabelText("Live camera preview");
    fireEvent.click(screen.getByRole("button", { name: "Capture photo" }));
    await screen.findByAltText("Captured leaf photo");
    await waitFor(() => expect(screen.getByRole("button", { name: "Analyse leaf" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Analyse leaf" }));
    expect(await screen.findByRole("heading", { level: 1, name: "Late blight" })).toBeInTheDocument();
    const call = f.mock.calls.find(([u]) => String(u).includes("/api/disease/predict"));
    const body = call[1].body;
    expect(call[1].method).toBe("POST");
    expect(body.get("image")).toBeInstanceOf(File);
    expect(body.get("image").name).toBe("camera-capture.jpg");
    expect(body.get("model")).toBe("vit");
    expect(screen.getByText("Prediction confidence: 93.8%")).toBeInTheDocument();   // the server's actual answer, shown as returned
  });

  it("an uploaded image is previewed and posted to the same endpoint", async () => {
    URL.createObjectURL = vi.fn(() => "blob:upload");
    URL.revokeObjectURL = vi.fn();
    const f = mockApi();
    renderApp("/detect");
    const input = await screen.findByLabelText("Leaf image");
    const file = new File(["jpegbytes"], "leaf.jpg", { type: "image/jpeg" });
    fireEvent.change(input, { target: { files: [file] } });
    expect(await screen.findByAltText("Selected leaf preview")).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Analyse leaf" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Analyse leaf" }));
    await screen.findByRole("heading", { level: 1, name: "Late blight" });
    const body = f.mock.calls.find(([u]) => String(u).includes("/api/disease/predict"))[1].body;
    expect(body.get("image").name).toBe("leaf.jpg");
  });

  it("rejects a non-image upload before contacting the server", async () => {
    const f = mockApi();
    renderApp("/detect");
    const input = await screen.findByLabelText("Leaf image");
    fireEvent.change(input, { target: { files: [new File(["hi"], "notes.txt", { type: "text/plain" })] } });
    expect(await screen.findByText("Please choose a JPG, PNG or WEBP image.")).toBeInTheDocument();
    expect(f.mock.calls.some(([u]) => String(u).includes("/api/disease/predict"))).toBe(false);
  });

  it("the camera tab and upload tab are linked to /capture and /detect", async () => {
    stubCameraEnvironment({ getUserMedia: vi.fn() });
    mockApi();
    renderApp("/detect");
    fireEvent.click(await screen.findByRole("tab", { name: "Use the camera" }));
    expect(await screen.findByRole("button", { name: "Start camera" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("tab", { name: "Upload a photo" }));
    expect(await screen.findByLabelText("Leaf image")).toBeInTheDocument();
  });

  it("tells the user which explanation method applies to the selected model", async () => {
    vi.stubGlobal("fetch", vi.fn(() => ok({ default: "vit", models: [
      { key: "vit", label: "ViT-B/16", role: "primary", kind: "vit", available: true, description: "d" },
      { key: "mobilenetv2", label: "MobileNetV2", role: "comparison", kind: "mobilenetv2", available: true, description: "d" }] })));
    render(<MemoryRouter initialEntries={["/detect"]}><App /></MemoryRouter>);
    expect(await screen.findByText(/attention rollout, available only for the ViT models/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: /MobileNetV2/ }));
    expect(screen.getByText(/Grad-CAM for this convolutional model; attention rollout exists only for the ViT/)).toBeInTheDocument();
  });
});

describe("confidence wording", () => {
  const result = (extra = {}) => ({ prediction: { confidence: 0.873 }, low_confidence: false, ...extra });

  it("shows 'Prediction confidence: XX%' with the required explanation and never calls it severity", () => {
    const { container } = render(<ConfidenceBlock result={result({ confidence_label: "Prediction confidence: 87.3%", confidence_note: CONF_SENTENCE })} />);
    expect(screen.getByText("Prediction confidence: 87.3%")).toBeInTheDocument();
    expect(screen.getByText(CONF_SENTENCE)).toBeInTheDocument();
    expect(screen.getByText(/not a calibrated probability/)).toBeInTheDocument();
    expect(container.textContent.toLowerCase()).not.toMatch(/severity|infection percentage|% infected/);
  });

  it("falls back to the same wording when the server did not send the label", () => {
    render(<ConfidenceBlock result={result()} />);
    expect(screen.getByText("Prediction confidence: 87.3%")).toBeInTheDocument();
    expect(screen.getByText(CONF_SENTENCE)).toBeInTheDocument();
  });
});

describe("heat-map panel", () => {
  const exp = {
    available: true, method: "attention_rollout", method_label: "Attention rollout (ViT)", reliable: true, image_size: { width: 300, height: 200 },
    original_jpeg_base64: "AAAA", heatmap_png_base64: "BBBB", overlay_png_base64: "CCCC",
    note: "Highlighted regions are where this model placed the most weight ... They are not confirmed infected pixels and not a lesion segmentation, and no infected-area percentage is computed.",
    method_note: "Method: attention rollout, available only for the ViT models",
  };

  it("shows the original and the overlay side by side with the same dimensions and an opacity control", () => {
    render(<ExplanationPanel exp={exp} modelLabel="ViT-B/16" />);
    const original = screen.getByAltText("Original leaf photo");
    expect(original).toHaveAttribute("width", "300");
    expect(original).toHaveAttribute("height", "200");
    const heat = screen.getByAltText(/Heatmap overlay: regions that influenced the model's prediction \(not confirmed infected areas\)/);
    expect(heat.parentElement.style.aspectRatio.replace(/\s/g, "")).toBe("300/200");
    expect(heat).toHaveStyle({ opacity: "0.55" });
    fireEvent.change(screen.getByLabelText("Heatmap opacity"), { target: { value: "20" } });
    expect(heat).toHaveStyle({ opacity: "0.2" });
    expect(screen.getByText("Heatmap opacity: 20%")).toBeInTheDocument();
  });

  it("states that highlighted regions influenced the prediction and are not confirmed infected pixels", () => {
    render(<ExplanationPanel exp={exp} modelLabel="ViT-B/16" />);
    expect(screen.getByText(/Highlighted regions influenced the model's prediction\./)).toBeInTheDocument();
    expect(screen.getByText(/not confirmed infected pixels and not a lesion segmentation/)).toBeInTheDocument();
    expect(screen.getByText(/available only for the ViT models/)).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/\d+(\.\d+)?\s*%\s*(of the leaf )?(is )?(infected|affected)/i);
  });

  it("shows NO image when no real explanation exists (no fake heat-map)", () => {
    const { container } = render(<ExplanationPanel exp={{ available: false, reason: "explanation failed: RuntimeError" }} modelLabel="Custom CNN" />);
    expect(container.querySelectorAll("img")).toHaveLength(0);
    expect(screen.getByText("explanation failed: RuntimeError")).toBeInTheDocument();
  });

  it("warns when the map has no clear focus", () => {
    render(<ExplanationPanel exp={{ ...exp, reliable: false }} modelLabel="ViT-B/16" />);
    expect(screen.getByText("No clear focus")).toBeInTheDocument();
  });

  it("labels Grad-CAM for convolutional models", () => {
    render(<ExplanationPanel exp={{ ...exp, method: "grad_cam", method_label: "Grad-CAM (convolutional network)", method_note: "Method: Grad-CAM ... attention rollout is available only for the ViT." }} modelLabel="MobileNetV2" />);
    expect(screen.getByText(/Grad-CAM \(convolutional network\) · MobileNetV2/)).toBeInTheDocument();
  });
});

describe("healthy vs diseased comparison panel", () => {
  const diseased = {
    status: "diseased", plant: "Tomato", disease: "Late blight", prediction_confidence: 0.87,
    reference: { available: true, crop: "Tomato", image_url: "/api/reference/healthy/tomato", caption: "Healthy Tomato reference example (not your photo)",
      provenance: { dataset_label: "Tomato___healthy", agreeing_models: ["cnn", "legacy_vit_reference", "mobilenetv2", "vit"], source_dataset_path: "MP_dataset/Tomato___healthy/x.JPG" } },
    healthy_appearance: { available: true, text: "No disease symptoms: leaves are uniformly green.", source: { document: "legacy_flask_app/knowledge_base/tomato/healthy.md", section: "Symptoms" } },
    disease_symptoms: { available: true, text: "Large, irregular, water-soaked lesions.", source: { document: "legacy_flask_app/knowledge_base/tomato/late_blight.md", section: "Symptoms" } },
    distinguishing_features: { available: true, text: "Unlike early blight's ringed lesions.", source: { document: "legacy_flask_app/knowledge_base/tomato/late_blight.md", section: "Distinguishing Features" } },
    note: "The reference is an example photograph ... not an automated measurement of your image.",
  };

  it("puts the user's photo and the healthy reference side by side and clearly distinguishes them", () => {
    render(<ComparisonPanel comparison={diseased} photo="data:image/jpeg;base64,AAAA" />);
    expect(screen.getByText("Your uploaded photo")).toBeInTheDocument();
    expect(screen.getByText("Reference example — not your photo")).toBeInTheDocument();
    expect(screen.getByAltText("Your uploaded leaf")).toHaveAttribute("src", "data:image/jpeg;base64,AAAA");
    expect(screen.getByAltText(/Healthy Tomato reference example from the dataset \(not your photo\)/)).toHaveAttribute("src", "/api/reference/healthy/tomato");
    expect(screen.getByText("Predicted: diseased")).toBeInTheDocument();
    expect(screen.getByText(/Late blight/, { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByText(/Prediction confidence: 87.0%/)).toBeInTheDocument();
  });

  it("explains differences only with knowledge-base text that cites its source", () => {
    render(<ComparisonPanel comparison={diseased} photo={null} />);
    expect(screen.getByText("Large, irregular, water-soaked lesions.")).toBeInTheDocument();
    expect(screen.getByText("No disease symptoms: leaves are uniformly green.")).toBeInTheDocument();
    expect(screen.getByText(/tomato\/late_blight\.md › Symptoms/)).toBeInTheDocument();
    expect(screen.getByText(/not an automated measurement of your image/)).toBeInTheDocument();
    expect(screen.getByText("Your photo is no longer available in this session.")).toBeInTheDocument();
  });

  it("a healthy prediction is labelled healthy and shows no disease name", () => {
    const healthy = { ...diseased, status: "healthy", disease: null, warning_signs: { available: true, text: "Watch for yellow-orange spotting.", source: { document: "d", section: "Warning Signs" } } };
    delete healthy.disease_symptoms; delete healthy.distinguishing_features;
    render(<ComparisonPanel comparison={healthy} photo="x" />);
    expect(screen.getByText("Predicted: healthy")).toBeInTheDocument();
    expect(screen.getByText("Watch for yellow-orange spotting.")).toBeInTheDocument();
  });

  it("states plainly when no healthy reference exists and shows no reference image", () => {
    const orange = { ...diseased, plant: "Orange", disease: "Huanglongbing",
      reference: { available: false, reason: "No healthy reference image is available for Orange: the dataset has no healthy class for this crop." } };
    const { container } = render(<ComparisonPanel comparison={orange} photo="x" />);
    expect(screen.getByText("No reference available")).toBeInTheDocument();
    expect(screen.getByText(/dataset has no healthy class for this crop/)).toBeInTheDocument();
    expect(container.querySelectorAll("img")).toHaveLength(1); // only the user's own photo
  });
});

describe("structured guidance", () => {
  const field = (key, title, extra = {}) => ({ key, title, status: "available", origin: "knowledge_base", text: `${title} text`, note: null,
    source: { document: "legacy_flask_app/knowledge_base/tomato/late_blight.md", section: title }, ...extra });
  const base = {
    available: true, treatment_status: "source_available", is_healthy: false, general_guidance: ["Follow the product label."],
    sources: [{ document: "legacy_flask_app/knowledge_base/tomato/late_blight.md" }], provenance_note: "project-authored; no external citation",
    safety_note: null, disclaimer: "Informational only.", extra_fields: [],
    fields: [field("disease_name", "Disease name"), field("affected_crop", "Affected crop"), field("symptoms", "Symptoms"),
      field("treatment_options", "Treatment options")],
  };

  it("shows source-labelled fields, separate general guidance and the source list", () => {
    render(<StructuredGuidance guidance={base} />);
    expect(screen.getByText("Symptoms text")).toBeInTheDocument();
    expect(screen.getAllByText("From the knowledge base (verbatim)").length).toBeGreaterThan(0);
    expect(screen.getByText(/general — not from the disease document/)).toBeInTheDocument();
    expect(screen.getByText("Follow the product label.")).toBeInTheDocument();
    expect(screen.getByText("Source references")).toBeInTheDocument();
    expect(screen.getByText("project-authored; no external citation")).toBeInTheDocument();
  });

  it("says clearly when treatment information is unavailable instead of filling it in", () => {
    const missing = { ...base, treatment_status: "unavailable", fields: base.fields.map((f) => f.key === "treatment_options"
      ? { ...f, status: "unavailable", origin: null, source: null, text: "Reliable treatment information for this condition is not available in the Plantify knowledge base. Please consult a local agricultural extension service." } : f) };
    render(<StructuredGuidance guidance={missing} />);
    expect(screen.getByText("Treatment information unavailable")).toBeInTheDocument();
    expect(screen.getByText("Information unavailable.")).toBeInTheDocument();
    expect(screen.queryByText("Treatment options text")).toBeNull();
  });

  it("shows a 'no guidance' banner for a class the knowledge base does not cover", () => {
    render(<StructuredGuidance guidance={{ available: false, message: "Reliable treatment information ... consult a local agricultural extension service." }} />);
    expect(screen.getByText("No guidance available")).toBeInTheDocument();
  });

  it("shows the chemical safety note when the server sends it", () => {
    render(<StructuredGuidance guidance={{ ...base, safety_note: "Safety note: no dosages." }} />);
    expect(screen.getByText("Safety note: no dosages.")).toBeInTheDocument();
  });
});
