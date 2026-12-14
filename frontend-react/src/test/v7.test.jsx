// V7 result tiers in the UI (fixtures copied from analysis.test.jsx). Original: Evidence-checked analysis in the UI: confirmed / uncertain / rejected displays, the three kinds of accuracy kept apart, model comparison, evidence and
// citations, feedback form wording, the external-evaluation card, and the Detect-page mode switch.
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App.jsx";
import { TierCard } from "../components/AnalysisPanels.jsx";

const ok = (data) => Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ success: true, data }) });
const renderAt = (path, state) => render(<MemoryRouter initialEntries={[state ? { pathname: path, state } : path]}><App /></MemoryRouter>);

const CLASSES = ["Tomato___Early_blight", "Tomato___Late_blight", "Tomato___healthy"];
const model = (key, label, pred, conf, agrees, acc) => ({
  key, label, role: key === "vit" ? "primary" : "comparison", kind: key, version: `${key}_v1`, checkpoint: `ml/${key}`, checkpoint_sha256: `${key}`.padEnd(64, "a"),
  held_out_test_accuracy: { value: acc, n_images: 9645, split: "PlantVillage held-out test split", meaning: "accuracy of this model on the laboratory-photograph test set, NOT the accuracy for this image" },
  predicted_label: pred, predicted_crop: pred.split("___")[0], predicted_disease: pred.split("___")[1].replace(/_/g, " "), confidence: conf, calibrated_confidence: conf, agrees_with_primary: agrees,
  top3: [], per_class_scores: Object.fromEntries(CLASSES.map((c) => [c, c === pred ? conf : (1 - conf) / 2])), score_meaning: "softmax output of the model for each class (not accuracy, not severity, not a calibrated probability)",
});
const EXTERNAL = {
  available: true, n_supported_field_images: 5175, primary_model_accuracy: { k: 1900, n: 5175, rate: 0.3671, ci95: [0.3541, 0.3804] }, macro_f1: 0.31, target_95_percent_reached: false,
  confirmed_coverage: { rate: 0.0081 }, datasets: {}, meaning: "x",
};
const ACC = {
  model_evaluation_accuracy: [{ model: "ViT-B/16", value: 0.9978, n_images: 9645, split: "PlantVillage held-out test split", meaning: "m" }],
  external_field_evaluation: EXTERNAL, this_image: { prediction_confidence: 0.998, meaning: "the primary model's score for its predicted class for THIS image" },
  distinguish: ["a", "b", "c"],
};
const REF = (i, label, match) => ({ ref_id: i, thumbnail_url: `/api/rag/reference/${i}`, raw_label: label, plant: "Tomato", disease: label.split("___")[1].replace(/_/g, " "), similarity: 0.97 - i / 100,
  source: "lab", dataset: "PlantVillage", license: "CC0-1.0", matches_candidate: match });
const PASSAGE = { aspect: "symptoms", section: "Symptoms", document: "legacy_flask_app/knowledge_base/tomato/early_blight.md", text: "Dark concentric rings on older leaves.", similarity: 0.8 };
const BASE = {
  analysis_id: "a1b2c3d4e5f60718293a4b5c6d7e8f90", primary_model: "vit", latency_ms: 812.5,
  image_analysis: {}, accuracy_context: ACC, history_saved: false,
};
const CONFIRMED = {
  ...BASE, status: "CONFIRMED", state: "SUPPORTED_PREDICTION",
  candidate: { raw_label: "Tomato___Early_blight", crop: "Tomato", disease: "Early blight", is_healthy: false, prediction_confidence: 0.998, calibrated_confidence: 0.999, model: "vit", confirmed: true },
  models: [model("vit", "ViT-B/16", "Tomato___Early_blight", 0.998, true, 0.9978), model("mobilenetv2", "MobileNetV2", "Tomato___Early_blight", 0.99, true, 0.9973), model("cnn", "Custom CNN", "Tomato___Early_blight", 0.97, true, 0.9962)],
  visual_references: [REF(1, "Tomato___Early_blight", true), REF(2, "Tomato___Early_blight", true)],
  verification: { status: "CONFIRMED", rag_verification_status: "verified", reasons: [], reason_text: [], summary: "Confirmed: Tomato — Early blight. 3 of 3 trained models agree.",
    checks: { model_agreement: { n_agree: 3, of: 3, agreeing_models: ["vit", "mobilenetv2", "cnn"], disagreeing_models: [] },
      visual_references: { share_for_candidate: 1, leading_reference_label: "Tomato___Early_blight", leading_reference_share: 1, k: 5, reference_index_size: 2188 },
      knowledge_base: { evidence_available: true, candidate_document_rank_for_name_query: 1 }, calibrated_confidence: { value: 0.999, temperature: 0.6 }, tier: "laboratory-style photograph" } },
  evidence: { retrieved_by: "x", passages: [PASSAGE], sources: [PASSAGE.document], note: "verbatim knowledge-base text; the knowledge base is project-authored without literature citations" },
  recommendations: { available: true, treatment_status: "available", safety_note: "Follow the label.", general_guidance: ["Rotate crops."], sources: [{ document: PASSAGE.document }], provenance_note: "p", disclaimer: "d",
    fields: [{ key: "disease_name", title: "Disease", text: "Early blight" }, { key: "affected_crop", title: "Affected crop", text: "Tomato" },
      { key: "symptoms", title: "Symptoms", text: "Dark concentric rings on older leaves.", status: "available", origin: "knowledge_base", source: { document: PASSAGE.document, section: "Symptoms" } },
      { key: "treatment", title: "Treatment", text: "Remove infected leaves.", status: "available", origin: "knowledge_base", source: { document: PASSAGE.document, section: "Treatment" } },
      { key: "prevention", title: "Prevention", text: "Space plants for airflow.", status: "available", origin: "knowledge_base", source: { document: PASSAGE.document, section: "Prevention" } }], extra_fields: [] },
};
const UNCERTAIN = {
  ...BASE, status: "UNCERTAIN", state: "UNCERTAIN_PREDICTION",
  candidate: { raw_label: "Cherry_(including_sour)___Powdery_mildew", crop: "Cherry", disease: "Powdery mildew", is_healthy: false, prediction_confidence: 0.7, calibrated_confidence: 0.8, model: "vit", confirmed: false },
  models: [model("vit", "ViT-B/16", "Tomato___Early_blight", 0.7, true, 0.9978), model("mobilenetv2", "MobileNetV2", "Tomato___Late_blight", 0.6, false, 0.9973), model("cnn", "Custom CNN", "Tomato___healthy", 0.5, false, 0.9962)],
  visual_references: [REF(3, "Tomato___Late_blight", false)],
  verification: { status: "UNCERTAIN", rag_verification_status: "evidence_disagrees", reasons: ["field_photographs_not_verifiable", "model_disagreement"],
    reason_text: ["This looks like a real-world (non-laboratory) photograph. No verification rule reached its precision target.", "The three trained models do not agree on the same disease."],
    summary: "Not confirmed. The primary model suggests Tomato — Early blight, but the most similar reference photographs are labelled Tomato — Late blight. Neither is confirmed.",
    checks: { model_agreement: { n_agree: 1, of: 3, agreeing_models: ["vit"], disagreeing_models: [{ key: "mobilenetv2", label: "MobileNetV2", predicted_label: "Tomato___Late_blight", predicted_crop: "Tomato", predicted_disease: "Late blight" }] },
      visual_references: { share_for_candidate: 0, leading_reference_label: "Tomato___Late_blight", leading_reference_share: 1, k: 5, reference_index_size: 2188 },
      knowledge_base: { evidence_available: true, candidate_document_rank_for_name_query: 1 }, calibrated_confidence: { value: 0.8, temperature: 0.6 }, tier: "real-world photograph" } },
  evidence: { retrieved_by: "x", passages: [PASSAGE], sources: [PASSAGE.document], note: "n" },
  uncertain: {
    why: ["The three trained models do not agree on the same disease."], no_diagnosis_confirmed: true,
    models_that_disagree: [{ key: "mobilenetv2", label: "MobileNetV2", predicted_label: "Tomato___Late_blight", predicted_crop: "Tomato", predicted_disease: "Late blight" }],
    candidate_comparison: [{ raw_label: "Tomato___Early_blight", plant: "Tomato", disease: "Early blight", confirmed: false, role: "primary model's prediction", visual_reference_share: 0,
      symptoms: { text: "Dark concentric rings on older leaves.", source: { document: PASSAGE.document, section: "Symptoms" } }, distinguishing_features: null, warning_signs: null, when_to_consult_an_expert: null }],
    additional_photographs_needed: [{ section: "How to take a suitable photo", text: "Photograph one leaf and let it fill most of the frame." }],
    safe_plant_care: ["Do not choose or apply any chemical product on the basis of this unconfirmed result.", "Take several clear photographs.", "Ask an extension service."],
    measured_reliability_of_agreement: { statement: "On independent real-world photographs, results in which all three models and the visual references agreed were correct 81% of the time (136 of 167; 95% CI 75–87%). That is not a confirmation." },
  },
};
const REJECTED = {
  ...BASE, status: "REJECTED", state: "UNSUPPORTED_CROP", candidate: null, models: [], visual_references: [],
  verification: { status: "REJECTED", rag_verification_status: "not_applicable", reasons: ["x"], summary: "The image was rejected before any diagnosis: this crop is not supported." },
  guidance: { state: "UNSUPPORTED_CROP", title: "Unsupported crop or photo style", why: "This looks like a leaf, but not one of the supported crops.", request: "Please submit a clear photograph of a single leaf from a supported crop.",
    supported_crops: [{ crop: "Tomato", conditions: ["Late Blight"], healthy_class: true, documents: [] }], supported_crops_source: "kb", limitations: [] },
};

beforeEach(() => { vi.restoreAllMocks(); sessionStorage.clear(); });
afterEach(() => { vi.unstubAllGlobals(); });

const TIER = (key, extra = {}) => ({ key, label: { CONFIRMED: "Confirmed", PROBABLE: "Probable — not confirmed", UNCERTAIN: "Uncertain", UNSUPPORTED: "Possibly unsupported crop or photo style", UNSUITABLE: "Unsuitable image" }[key],
  kind: { CONFIRMED: "ok", PROBABLE: "info", UNCERTAIN: "warn", UNSUPPORTED: "warn", UNSUITABLE: "err" }[key], headline: "Headline for " + key, meaning: "Meaning for " + key + ". Development evidence (not an independent test): 89%.",
  order: ["CONFIRMED", "PROBABLE", "UNCERTAIN", "UNSUPPORTED", "UNSUITABLE"], fused_confidence: 0.71, confirmation_threshold: 0.9514, probable_threshold: 0.5, note: "n", ...extra });

describe("TierCard", () => {
  it.each(["CONFIRMED", "PROBABLE", "UNCERTAIN", "UNSUPPORTED", "UNSUITABLE"])("shows the five steps and marks %s as the current one", (key) => {
    render(<TierCard tier={TIER(key)} />);
    const card = screen.getByTestId("tier-card");
    expect(card).toHaveAttribute("data-tier", key);
    const steps = within(card).getAllByRole("listitem");
    expect(steps.map((s) => s.textContent)).toEqual(["Confirmed", "Probable", "Uncertain", "Unsupported crop?", "Unsuitable image"]);
    expect(steps.filter((s) => s.getAttribute("aria-current") === "step")).toHaveLength(1);
    expect(within(card).getByRole("heading", { level: 2 })).toHaveTextContent(TIER(key).label);
  });

  it("shows the fused confidence against both thresholds once (printed value only when asked) and says confidence is not a guarantee", () => {
    const { rerender } = render(<TierCard tier={TIER("PROBABLE")} showValue />);
    const card = screen.getByTestId("tier-card");
    expect(card).toHaveTextContent("Fused confidence: 71.0%");
    const meter = within(card).getByRole("meter");
    expect(meter).toHaveAttribute("aria-valuenow", "71");
    expect(meter.getAttribute("aria-label")).toMatch(/confirmed from 95\.1%/);
    expect(meter.getAttribute("aria-label")).toMatch(/probable from 50\.0% when both models agree/);
    expect(card).toHaveTextContent(/not a guarantee/);
    rerender(<TierCard tier={TIER("PROBABLE")} />);                                  // the header already prints the value: the card does not repeat it
    expect(screen.getByTestId("tier-card")).not.toHaveTextContent("Fused confidence: 71.0%");
  });

  it("renders nothing for a result without a tier (older backend)", () => {
    const { container } = render(<TierCard tier={undefined} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("analysis page with tiers", () => {
  it("a PROBABLE result names the candidate as probable, still gives no diagnosis and no treatment plan", () => {
    renderAt("/analysis", { result: { ...UNCERTAIN, candidate: { ...UNCERTAIN.candidate, raw_label: "Tomato___Early_blight", crop: "Tomato", disease: "Early blight" }, tier: TIER("PROBABLE") } });
    expect(screen.getByRole("heading", { level: 1, name: "Probable: Early blight" })).toBeInTheDocument();
    expect(screen.getByText(/No diagnosis is given/)).toBeInTheDocument();
    expect(screen.getByTestId("tier-card")).toHaveAttribute("data-tier", "PROBABLE");
    expect(screen.queryByText("Treatment")).toBeNull();
    expect(screen.queryByRole("link", { name: "Ask the assistant about this" })).toBeNull();
  });

  it("an UNCERTAIN result keeps the existing 'Not confirmed' headline and shows the tier card", () => {
    renderAt("/analysis", { result: { ...UNCERTAIN, tier: TIER("UNCERTAIN") } });
    expect(screen.getByRole("heading", { level: 1, name: "Not confirmed" })).toBeInTheDocument();
    expect(screen.getByTestId("tier-card")).toHaveAttribute("data-tier", "UNCERTAIN");
  });

  it("a CONFIRMED result shows the tier card above the usual content", () => {
    renderAt("/analysis", { result: { ...CONFIRMED, tier: TIER("CONFIRMED") } });
    expect(screen.getByRole("heading", { level: 1, name: "Early blight" })).toBeInTheDocument();
    expect(screen.getByTestId("tier-card")).toHaveAttribute("data-tier", "CONFIRMED");
  });
});

describe("Detect page defaults to the full evidence-checked analysis when it is available", () => {
  it("selects 'Evidence-checked analysis' once the health check reports the analysis as available", async () => {
    vi.stubGlobal("fetch", vi.fn((url) => {
      if (String(url).includes("/api/health")) return ok({ status: "ok", image_aware_analysis: { available: true } });
      if (String(url).includes("/api/models")) return ok({ default: "vit_rw_v3", models: [{ key: "vit_rw_v3", label: "ViT-B/16", available: true, role: "primary", description: "d", kind: "vit" }] });
      return ok({});
    }));
    renderAt("/detect");
    await waitFor(() => expect(screen.getByRole("radio", { name: /Evidence-checked analysis/ })).toBeChecked());
  });
});
