import { useState } from "react";
import { api } from "../api/client.js";
import { Banner, ConfidenceBar } from "./widgets.jsx";

const CONFIDENCE_NOTE =
  "Prediction confidence represents the model's score for its predicted class. It does not indicate the percentage of the leaf or plant affected by disease.";

// ---- confidence (reviewer requirement: exact wording, never severity / infection percentage) --------------------------
export function ConfidenceBlock({ result }) {
  const p = result.prediction;
  const label = result.confidence_label || `Prediction confidence: ${(p.confidence * 100).toFixed(1)}%`;
  return (
    <div className="confblock">
      <p className="confblock__label"><strong>{label}</strong></p>
      <ConfidenceBar value={p.confidence} low={result.low_confidence} />
      <p className="muted small confblock__note">{result.confidence_note || CONFIDENCE_NOTE}</p>
      <p className="muted small">The score is not a calibrated probability: a high value does not guarantee the prediction is correct.</p>
    </div>
  );
}

// ---- healthy vs diseased comparison ------------------------------------------------------------------------------------
function KbBlock({ title, block }) {
  if (!block) return null;
  return (
    <div className="cmp__text">
      <h4>{title}</h4>
      {block.available ? (
        <>
          <p>{block.text}</p>
          <p className="muted small">Source: {block.source.document} › {block.source.section}</p>
        </>
      ) : (
        <p className="muted">Not available in the knowledge base.</p>
      )}
    </div>
  );
}

export function ComparisonPanel({ comparison, photo }) {
  if (!comparison) return null;
  const healthy = comparison.status === "healthy";
  const ref = comparison.reference || {};
  return (
    <div className="card cmp" aria-label="Healthy versus diseased comparison">
      <h2>Healthy vs diseased comparison</h2>
      <p>
        <span className={`badge ${healthy ? "badge--ok" : "badge--warn"}`}>{healthy ? "Predicted: healthy" : "Predicted: diseased"}</span>
        {!healthy && <strong className="cmp__disease"> {comparison.disease}</strong>} <span className="muted">on {comparison.plant}</span>
      </p>
      <p className="muted small">
        Prediction confidence: {(comparison.prediction_confidence * 100).toFixed(1)}% — the model's score for this prediction, not the
        share of the leaf that is affected.
      </p>

      <div className="cmp__images">
        <figure className="cmp__fig cmp__fig--user">
          <figcaption><span className="badge badge--ok">Your uploaded photo</span></figcaption>
          {photo ? <img className="photo" src={photo} alt="Your uploaded leaf" /> : <p className="muted">Your photo is no longer available in this session.</p>}
        </figure>
        {ref.available ? (
          <figure className="cmp__fig cmp__fig--ref">
            <figcaption><span className="badge badge--muted">Reference example — not your photo</span></figcaption>
            <img className="photo" src={api.assetUrl(ref.image_url)} alt={`Healthy ${ref.crop} reference example from the dataset (not your photo)`} />
            <p className="muted small">
              {ref.caption}. Dataset label “{ref.provenance.dataset_label}”; {ref.provenance.agreeing_models.length} classifiers independently
              predicted it as healthy. Source file: {ref.provenance.source_dataset_path}.
            </p>
          </figure>
        ) : (
          <figure className="cmp__fig cmp__fig--ref">
            <figcaption><span className="badge badge--muted">No reference available</span></figcaption>
            <p className="muted">{ref.reason || "No verified healthy reference image is available for this crop."}</p>
          </figure>
        )}
      </div>

      <div className="cmp__columns">
        {!healthy && <KbBlock title={`Typical symptoms of ${comparison.disease} (knowledge base)`} block={comparison.disease_symptoms} />}
        <KbBlock title={`A healthy ${comparison.plant} leaf (knowledge base)`} block={comparison.healthy_appearance} />
      </div>
      {!healthy && comparison.distinguishing_features && comparison.distinguishing_features.available && (
        <KbBlock title="How it is told apart from similar problems (knowledge base)" block={comparison.distinguishing_features} />
      )}
      {healthy && <KbBlock title="Signs to watch for (knowledge base)" block={comparison.warning_signs} />}
      <p className="muted small">{comparison.note}</p>
    </div>
  );
}

// ---- explanation heat-map -----------------------------------------------------------------------------------------------
export function ExplanationPanel({ exp, modelLabel }) {
  const [opacity, setOpacity] = useState(55);
  if (!exp) return null;
  if (!exp.available) {
    return <Banner kind="info" title="No heatmap">{exp.reason}</Banner>;
  }
  const { width, height } = exp.image_size;
  return (
    <div className="card xai" aria-label="Where the model looked">
      <h2>Where the model looked</h2>
      <p className="muted small">{exp.method_label} · {modelLabel}</p>
      <div className="xai__pair">
        <figure>
          <figcaption>Original photo</figcaption>
          <img className="photo" width={width} height={height} src={`data:image/jpeg;base64,${exp.original_jpeg_base64}`} alt="Original leaf photo" />
        </figure>
        <figure>
          <figcaption>Heatmap overlay</figcaption>
          <div className="xai__stack" style={{ aspectRatio: `${width} / ${height}` }}>
            <img className="photo" src={`data:image/jpeg;base64,${exp.original_jpeg_base64}`} alt="" aria-hidden="true" />
            <img className="photo xai__heat" style={{ opacity: opacity / 100 }} src={`data:image/png;base64,${exp.heatmap_png_base64}`}
              alt="Heatmap overlay: regions that influenced the model's prediction (not confirmed infected areas)" />
          </div>
        </figure>
      </div>
      <label className="xai__slider">
        Heatmap opacity: {opacity}%
        <input type="range" min="0" max="100" value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} aria-label="Heatmap opacity" />
      </label>
      <div className="xai__legend" aria-hidden="true"><span>less influence</span><span className="xai__bar" /><span>more influence</span></div>
      {!exp.reliable && <Banner kind="warn" title="No clear focus">This map is nearly uniform or empty for this photo, so no region should be read from it.</Banner>}
      <p><strong>Highlighted regions influenced the model's prediction.</strong> They are not confirmed infected pixels.</p>
      <p className="muted small">{exp.note}</p>
      <p className="muted small">{exp.method_note}</p>
      <details className="vdetails">
        <summary>What this map can and cannot tell you</summary>
        <ul className="small">
          <li>It shows which parts of the photo influenced <em>this model's</em> score for the class shown. It is <strong>not</strong> proof that a disease is present and not a lesion or severity map.</li>
          <li>It can highlight the background, the leaf edge or a shadow instead of a lesion; check it against what you can see on the leaf.</li>
          <li>Different models use different methods (ViT: attention rollout; MobileNetV2: Grad-CAM), so two maps are not directly comparable and are never averaged.</li>
          <li>A map is drawn for the class that was decided, even when the model was unsure about it.</li>
        </ul>
      </details>
    </div>
  );
}

// ---- structured, source-labelled guidance ------------------------------------------------------------------------------
const ORIGIN = {
  knowledge_base: ["From the knowledge base (verbatim)", "badge--ok"],
  disease_description_json: ["From the curated disease JSON (verbatim)", "badge--ok"],
};

function Field({ f }) {
  const [label, cls] = ORIGIN[f.origin] || [null, null];
  return (
    <div className={`card guide ${f.status === "unavailable" ? "guide--missing" : ""}`}>
      <h2>{f.title}{label && <span className={`badge ${cls}`}>{label}</span>}</h2>
      {f.status === "unavailable" ? (
        <p className="guide__missing"><strong>Information unavailable.</strong> {f.text}</p>
      ) : (
        <>
          {f.note && <p className="muted small">{f.note}</p>}
          <p className="guide__text">{f.text}</p>
          {f.source && <p className="muted small">Source: {f.source.document} › {f.source.section}</p>}
        </>
      )}
    </div>
  );
}

// compact: the page header already names the crop and the disease, so the summary card (which would repeat them) is left out and the source list is folded away
export function StructuredGuidance({ guidance, compact = false }) {
  if (!guidance || !guidance.available) {
    return (
      <Banner kind="info" title="No guidance available">
        {(guidance && guidance.message) || "The knowledge base has no entry for this class."}
      </Banner>
    );
  }
  return (
    <>
      {guidance.treatment_status === "unavailable" && (
        <Banner kind="warn" title="Treatment information unavailable">
          Reliable treatment information for this condition is not available in the Plantify knowledge base. Please consult a local
          agricultural extension service.
        </Banner>
      )}
      {!compact && (
        <div className="card guide guide--summary">
          <dl>
            {guidance.fields.filter((f) => f.key === "disease_name" || f.key === "affected_crop").map((f) => (
              <div key={f.key}><dt>{f.title}</dt><dd>{f.text}{f.source && <span className="muted small"> — {f.source.document} › {f.source.section}</span>}</dd></div>
            ))}
          </dl>
        </div>
      )}
      {guidance.fields.filter((f) => f.key !== "disease_name" && f.key !== "affected_crop").map((f) => <Field key={f.key} f={f} />)}
      {guidance.extra_fields.filter((f) => f.status === "available").map((f) => <Field key={f.key} f={f} />)}
      {guidance.safety_note && <Banner kind="warn" title="Chemical products">{guidance.safety_note}</Banner>}
      <div className="card guide guide--general">
        <h2>General guidance <span className="badge badge--muted">general — not from the disease document</span></h2>
        <ul>{guidance.general_guidance.map((t) => <li key={t}>{t}</li>)}</ul>
      </div>
      {compact ? (
        <details className="acc">
          <summary>Source references</summary>
          <div className="acc__body">
            <ul>{guidance.sources.map((s) => <li key={s.document}>{s.document}</li>)}</ul>
            <p className="muted small">{guidance.provenance_note}</p>
            <p className="muted small">{guidance.disclaimer}</p>
          </div>
        </details>
      ) : (
        <div className="card guide">
          <h2>Source references</h2>
          <ul>{guidance.sources.map((s) => <li key={s.document}>{s.document}</li>)}</ul>
          <p className="muted small">{guidance.provenance_note}</p>
          <p className="muted small">{guidance.disclaimer}</p>
        </div>
      )}
    </>
  );
}
