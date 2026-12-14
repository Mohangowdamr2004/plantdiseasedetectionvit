// Evidence-checked analysis in the UI: confirmed / uncertain / rejected displays, the three kinds of accuracy kept apart, model comparison, evidence and
// citations, feedback form wording, the external-evaluation card, and the Detect-page mode switch.
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App.jsx";
import { RAG_STATUS } from "../components/AnalysisPanels.jsx";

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

describe("confirmed analysis", () => {
  beforeEach(() => renderAt("/analysis", { result: CONFIRMED }));

  it("shows crop, disease, prediction confidence and the status", () => {
    expect(screen.getByRole("heading", { level: 1, name: "Early blight" })).toBeInTheDocument();
    expect(screen.getByText("Tomato", { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByText(/Prediction confidence:/)).toHaveTextContent("99.8%");
    expect(screen.getAllByText(/not accuracy, not severity/).length).toBeGreaterThan(0);
    expect(document.querySelector('[data-state="SUPPORTED_PREDICTION"]')).not.toBeNull();
  });

  it("lists the three models with agreement, held-out accuracy, version and checkpoint hash", () => {
    const table = within(screen.getByTestId("model-comparison"));
    for (const k of ["vit", "mobilenetv2", "cnn"]) expect(document.querySelector(`tr[data-model="${k}"]`)).not.toBeNull();
    expect(table.getAllByText("agrees")).toHaveLength(3);
    expect(table.getByText("99.78%")).toBeInTheDocument();
    expect(table.getByRole("columnheader", { name: /Evaluation-set accuracy/ })).toBeInTheDocument();                  // V7 master pass: the column is named after the evaluation set, never 'held-out' unless it is one
    expect(table.getByRole("columnheader", { name: /Raw score/ })).toBeInTheDocument();
    expect(table.getByRole("columnheader", { name: /Calibrated score/ })).toBeInTheDocument();
    expect(table.getByText("vit_v1")).toBeInTheDocument();
    expect(table.getAllByText(/…/).length).toBeGreaterThanOrEqual(3);                       // shortened SHA-256 (full value in the title)
    expect(screen.getAllByText(/score for every one of the 3 classes/).length).toBe(3);
  });

  it("shows the evidence verification, reference photographs and cited knowledge-base passages", () => {
    const v = within(screen.getByTestId("verification-panel"));
    expect(v.getByText("Verified by evidence")).toBeInTheDocument();
    expect(v.getByText(/3 of 3 trained models predict/)).toBeInTheDocument();
    expect(v.getAllByRole("img").length).toBe(2);
    expect(v.getAllByRole("img")[0]).toHaveAttribute("src", "/api/rag/reference/1");
    expect(v.getByText("Dark concentric rings on older leaves.")).toBeInTheDocument();
    expect(v.getByText(/Source: legacy_flask_app\/knowledge_base\/tomato\/early_blight.md › Symptoms/)).toBeInTheDocument();
    expect(v.getByText(/does not classify the photo/)).toBeInTheDocument();
  });

  it("shows symptoms, treatment and prevention with their sources, and no uncertain panel", () => {
    expect(screen.getByRole("heading", { name: /^Treatment/ })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /^Prevention/ })).toBeInTheDocument();
    expect(screen.getByText("Space plants for airflow.")).toBeInTheDocument();
    expect(screen.queryByTestId("uncertain-panel")).toBeNull();
  });

  it("keeps the three notions apart", () => {
    const n = within(screen.getByTestId("accuracy-notions"));
    expect(n.getByText("1 · Model evaluation accuracy")).toBeInTheDocument();
    expect(n.getByText("2 · Confidence for this photograph")).toBeInTheDocument();
    expect(n.getByText("3 · Evidence verification")).toBeInTheDocument();
    expect(n.getByText((_, el) => el.tagName === "LI" && /ViT-B\/16: 99.78%/.test(el.textContent))).toBeInTheDocument();
    expect(n.getByText(/36.7%/)).toBeInTheDocument();
    expect(n.getByText(/target was not reached/)).toBeInTheDocument();
  });
});

describe("uncertain analysis", () => {
  beforeEach(() => renderAt("/analysis", { result: UNCERTAIN }));

  it("gives no diagnosis, no disease heading and no treatment", () => {
    expect(screen.getByRole("heading", { level: 1, name: "Not confirmed" })).toBeInTheDocument();
    expect(screen.getByText(/No diagnosis is given/)).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: /^Treatment/ })).toBeNull();
    expect(screen.queryByText(/Prediction confidence:/)).toBeNull();
    expect(document.querySelector('[data-status="UNCERTAIN"]')).not.toBeNull();
  });

  it("explains why, which models disagree, what extra photographs to take and safe general care", () => {
    const u = within(screen.getByTestId("uncertain-panel"));
    expect(u.getByText("No diagnosis is confirmed")).toBeInTheDocument();
    expect(u.getAllByText(/do not agree on the same disease/).length).toBeGreaterThan(0);
    expect(u.getByText(/MobileNetV2/)).toBeInTheDocument();
    expect(u.getByText("How to take a suitable photo")).toBeInTheDocument();
    expect(u.getByText(/Do not choose or apply any chemical product/)).toBeInTheDocument();
    expect(u.getAllByText(/not confirmed/).length).toBeGreaterThan(0);
  });

  it("states the measured reliability as a statement, not a confirmation", () => {
    expect(screen.getByText(/136 of 167/)).toBeInTheDocument();
    expect(screen.getByText(/That is not a confirmation/)).toBeInTheDocument();
  });

  it("flags disagreeing evidence without replacing the model's candidate", () => {
    const v = within(screen.getByTestId("verification-panel"));
    expect(v.getByText("Evidence disagrees with the prediction")).toBeInTheDocument();
    expect(v.getByText(/the leading label among them is Tomato — Late blight/)).toBeInTheDocument();
    expect(within(screen.getByTestId("model-comparison")).getAllByText("disagrees")).toHaveLength(2);
  });
});

describe("rejected analysis", () => {
  it("shows the no-diagnosis page with no model table, evidence, confidence or treatment", () => {
    renderAt("/analysis", { result: REJECTED });
    expect(screen.getAllByText(/No diagnosis is given for this image/).length).toBeGreaterThan(0);
    expect(document.querySelector('[data-state="UNSUPPORTED_CROP"]')).not.toBeNull();
    expect(screen.queryByTestId("model-comparison")).toBeNull();
    expect(screen.queryByTestId("verification-panel")).toBeNull();
    expect(screen.queryByText(/Prediction confidence/)).toBeNull();
  });

  it("an empty /analysis page points back to the detector", () => {
    renderAt("/analysis");
    expect(screen.getByText("No analysis to show")).toBeInTheDocument();
  });
});

describe("RAG status labels", () => {
  it("every status has a distinct label", () => {
    const labels = Object.values(RAG_STATUS).map((s) => s.label);
    expect(new Set(labels).size).toBe(labels.length);
    expect(Object.keys(RAG_STATUS).sort()).toEqual(["evidence_disagrees", "insufficient_evidence", "not_applicable", "partially_verified", "verified"]);
  });
});

describe("feedback form", () => {
  it("is described as pending, never ground truth, and submits the chosen label", async () => {
    const f = vi.fn((url) => String(url).includes("/api/feedback") ? ok({ id: 1, status: "pending", message: "Thank you. Your report is stored as PENDING: it is not ground truth and does not change any model.", image_stored: false }) : ok({}));
    vi.stubGlobal("fetch", f);
    renderAt("/analysis", { result: UNCERTAIN });
    const form = within(screen.getByTestId("feedback-form"));
    expect(form.getByText(/stored as/)).toHaveTextContent(/pending/);
    expect(form.getByText(/does not change any model/)).toBeInTheDocument();
    const select = form.getByLabelText("Correct condition");
    expect(within(select).queryByRole("option", { name: /Powdery mildew/ })).toBeNull();      // the model's own label is not offered as a "correction"
    fireEvent.change(select, { target: { value: "Tomato___Late_blight" } });
    fireEvent.click(form.getByRole("button", { name: "Send report" }));
    expect(await screen.findByText("Report received")).toBeInTheDocument();
    const [, init] = f.mock.calls.find(([u]) => String(u).includes("/api/feedback"));
    expect(init.body.get("claimed_label")).toBe("Tomato___Late_blight");
    expect(init.body.get("analysis_id")).toBe(UNCERTAIN.analysis_id);
    expect(init.body.get("consent_store_image")).toBeNull();                                  // no consent -> no image sent
  });

  it("asks for explicit consent before a photograph is sent", async () => {
    const f = vi.fn((url) => String(url).includes("/api/feedback") ? ok({ id: 2, status: "pending", message: "ok", image_stored: true }) : ok({}));
    vi.stubGlobal("fetch", f);
    const file = new File(["x"], "leaf.jpg", { type: "image/jpeg" });
    renderAt("/analysis", { result: UNCERTAIN, file });
    const form = within(screen.getByTestId("feedback-form"));
    fireEvent.change(form.getByLabelText("Correct condition"), { target: { value: "Tomato___healthy" } });
    fireEvent.click(form.getByRole("checkbox"));
    fireEvent.click(form.getByRole("button", { name: "Send report" }));
    await screen.findByText("Report received");
    const init = f.mock.calls.find(([u]) => String(u).includes("/api/feedback"))[1];
    expect(init.body.get("consent_store_image")).toBe("true");
    expect(init.body.get("image")).toBeTruthy();
  });
});

describe("external field evaluation on the Models page", () => {
  const PERF = { test_split: "s", models: [], references: [], unavailable: [] };
  const pooled = {
    n_supported_labelled: 5175, accuracy_overall_primary_model: { k: 1900, n: 5175, rate: 0.3671, ci95: [0.3541, 0.3804] },
    macro_precision_recall_f1: { precision: 0.449, recall: 0.332, f1: 0.315, n_classes: 31 }, confirmed_coverage: { k: 42, n: 5175, rate: 0.0081, ci95: [0.006, 0.011] },
    accuracy_of_confirmed: { k: 38, n: 42, rate: 0.9048, ci95: [0.7793, 0.9623] }, false_rejection_rate: { k: 2901, n: 5175, rate: 0.5606, ci95: [0.547, 0.5741] },
    not_confirmed_rate: { k: 5133, n: 5175, rate: 0.9919, ci95: [0.989, 0.994] }, target_95_percent_reached: false,
    provisional_agreement: { coverage: { rate: 0.0323, ci95: [0.0278, 0.0374] }, precision: { rate: 0.8144, ci95: [0.7486, 0.866] } },
    false_acceptance_rate_unsupported_images: { k: 1, n: 1276, rate: 0.0008, ci95: [0.0001, 0.0044] },
  };
  it("reports measured numbers, says plainly that the 95% target was not reached, and separates selective accuracy", async () => {
    vi.stubGlobal("fetch", vi.fn((url) => String(url).includes("/api/model/external-evaluation") ? ok({
      available: true, pooled_field_test: pooled, pv_test: { accuracy_overall_primary_model: { rate: 0.9978 }, confirmed_subset: { coverage: { rate: 0.9284 } } },
      unrelated_test_half: { false_acceptance_rate_unsupported_images: { k: 0, n: 595 } },
      datasets: { plantwild: { n_supported_labelled: 4115, accuracy_overall_primary_model: { rate: 0.2955 }, crop_level_accuracy_primary_model: { rate: 0.5687 }, status_distribution_all_images: { CONFIRMED: { rate: 0.0076 } } } } }) : ok(PERF)));
    renderAt("/compare");
    const card = within(await screen.findByTestId("external-evaluation"));
    expect(card.getByText("The 95% external-accuracy target was NOT reached")).toBeInTheDocument();
    expect(card.getAllByText(/36\.7%/).length).toBeGreaterThan(0);
    expect(card.getByText(/Accuracy within the confirmed subset \(selective accuracy, not overall\)/)).toBeInTheDocument();
    expect(card.getByText(/0 of 595/)).toBeInTheDocument();
    expect(card.getByText(/not a confirmation/)).toBeInTheDocument();
    expect(card.getByText("plantwild")).toBeInTheDocument();
  });
  it("says so when no external report exists", async () => {
    vi.stubGlobal("fetch", vi.fn((url) => String(url).includes("/api/model/external-evaluation") ? ok({ available: false, message: "No external field-image evaluation report exists." }) : ok(PERF)));
    renderAt("/compare");
    expect(await screen.findByText(/No external field-image evaluation report exists/)).toBeInTheDocument();
  });
});

describe("Detect page mode switch", () => {
  const models = { default: "vit", models: [{ key: "vit", label: "ViT-B/16", role: "primary", kind: "vit", available: true, description: "d" }] };
  const route = (health) => vi.fn((url, init) => {
    const u = String(url);
    if (u.includes("/api/models")) return ok(models);
    if (u.includes("/api/health")) return ok(health);
    if (u.includes("/api/disease/analyze")) return ok(CONFIRMED);
    return ok({});
  });
  beforeEach(() => { URL.createObjectURL = vi.fn(() => "blob:x"); URL.revokeObjectURL = vi.fn(); });

  it("offers the evidence-checked mode only when the backend reports it available", async () => {
    vi.stubGlobal("fetch", route({ status: "ok" }));
    renderAt("/detect");
    await screen.findByText("ViT-B/16");
    expect(screen.queryByLabelText("Analysis mode")).toBeNull();
    expect(screen.getByRole("button", { name: "Analyse leaf" })).toBeInTheDocument();
  });

  it("runs all three models through /api/disease/analyze and opens the analysis page", async () => {
    const f = route({ status: "ok", image_aware_analysis: { available: true } });
    vi.stubGlobal("fetch", f);
    renderAt("/detect");
    await screen.findByLabelText("Analysis mode");
    fireEvent.click(screen.getByRole("radio", { name: /Evidence-checked analysis/ }));
    expect(document.querySelector('input[name="model"]')).toBeNull();                              // the single-model chooser is replaced
    fireEvent.change(screen.getByLabelText("Leaf image"), { target: { files: [new File(["x"], "leaf.jpg", { type: "image/jpeg" })] } });
    const btn = await screen.findByRole("button", { name: "Analyse with evidence check" });
    await waitFor(() => expect(btn).toBeEnabled());
    fireEvent.click(btn);
    expect(await screen.findByRole("heading", { level: 1, name: "Early blight" })).toBeInTheDocument();
    expect(f.mock.calls.some(([u]) => String(u).includes("/api/disease/analyze"))).toBe(true);
    expect(f.mock.calls.some(([u]) => String(u).includes("/api/disease/predict"))).toBe(false);
  });
});

// v3 profile: no reference-photograph verification (rag_verification_status "not_applicable"), but the cited knowledge-base passages of a CONFIRMED result must still be shown.
describe("v3 profile: cited evidence without reference-photograph verification", () => {
  const V3_CONFIRMED = { ...CONFIRMED, visual_references: [], verification: { ...CONFIRMED.verification, rag_verification_status: "not_applicable", checks: {} } };

  it("a confirmed result shows the verbatim passages with their source file and section, and no 'verified by evidence' claim", () => {
    renderAt("/analysis", { result: V3_CONFIRMED });
    const panel = within(screen.getByTestId("cited-evidence"));
    expect(panel.getByText("Dark concentric rings on older leaves.")).toBeInTheDocument();
    expect(panel.getByText(/Source: legacy_flask_app\/knowledge_base\/tomato\/early_blight\.md › Symptoms/)).toBeInTheDocument();
    expect(screen.queryByText(/Verified by evidence/)).toBeNull();
    expect(screen.queryByTestId("verification-panel")).toBeNull();
  });

  it("an unconfirmed (uncertain) result never shows the evidence card", () => {
    renderAt("/analysis", { result: { ...UNCERTAIN, verification: { ...UNCERTAIN.verification, rag_verification_status: "not_applicable" } } });
    expect(screen.queryByTestId("cited-evidence")).toBeNull();
  });
});
