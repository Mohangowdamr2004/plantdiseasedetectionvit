import { Link } from "react-router-dom";
import { Banner } from "./widgets.jsx";

// One entry per response state, so every state is visibly different. `diagnosis: false` states never show a disease name.
export const STATE_META = {
  SUPPORTED_PREDICTION: { label: "Validated — disease predicted", kind: "ok", diagnosis: true },
  HEALTHY_PREDICTION: { label: "Validated — healthy predicted", kind: "ok", diagnosis: true },
  LOW_QUALITY_IMAGE: { label: "Low-quality image", kind: "warn", diagnosis: false },
  NON_PLANT_IMAGE: { label: "No plant detected", kind: "err", diagnosis: false },
  UNSUPPORTED_CROP: { label: "Unsupported crop or photo style", kind: "warn", diagnosis: false },
  OUT_OF_DISTRIBUTION: { label: "Outside the supported image domain", kind: "warn", diagnosis: false },
  UNCERTAIN_PREDICTION: { label: "Uncertain prediction — not confirmed", kind: "warn", diagnosis: false },
  VALIDATION_ERROR: { label: "Image could not be read", kind: "err", diagnosis: false },
};

const f = (v, d = 3) => (typeof v === "number" ? v.toFixed(d) : "n/a");

export function StateBadge({ state }) {
  const meta = STATE_META[state];
  if (!meta) return <span className="badge badge--muted">Not validated</span>;
  return <span className={`badge state state--${meta.kind}`} data-state={state}>{meta.label}</span>;
}

// the numbers behind the decision, for transparency (collapsed by default)
function Checks({ validation }) {
  const c = validation.checks;
  if (!c) return null;
  const rows = [
    ["Image quality", c.quality.passed ? "passed" : `failed (${c.quality.failures.join(", ")})`, `shorter side ${c.quality.min_side}px (min ${c.quality.min_side_threshold}px); sharpness ${f(c.quality.sharpness, 1)} (min ${f(c.quality.sharpness_threshold, 1)})`],
    ["Plant present (zero-shot CLIP)", c.plant_presence.performed ? (c.plant_presence.passed ? "passed" : "failed") : "not performed",
      c.plant_presence.performed ? `plant score ${f(c.plant_presence.plant_prob)} (min ${f(c.plant_presence.plant_threshold)}); leaf score ${f(c.plant_presence.leaf_prob)} (leaf-like ≥ ${f(c.plant_presence.leaf_threshold)})` : "detector unavailable"],
    ["Resembles supported leaf photos", c.domain.passed ? "passed" : "failed", `${c.domain.method} score ${f(c.domain.score, 2)} (min ${f(c.domain.threshold, 2)})`],
    ["Calibrated score of best candidate", c.uncertainty.passed ? "passed" : "failed", `${f(c.uncertainty.calibrated_confidence)} (min ${f(c.uncertainty.threshold)}; temperature ${f(c.uncertainty.temperature)})`],
  ];
  return (
    <details className="vdetails">
      <summary>How this was decided (technical details)</summary>
      <table className="table"><thead><tr><th>Check</th><th>Result</th><th>Value vs threshold</th></tr></thead>
        <tbody>{rows.map(([a, b, d]) => <tr key={a}><td>{a}</td><td>{b}</td><td className="wrap">{d}</td></tr>)}</tbody></table>
      <p className="muted small">Thresholds were derived from validation data and a separate development set of unrelated images by fixed rules (see docs/TESTING_REPORT.md); they are not hand-picked.</p>
    </details>
  );
}

function Limitations({ items }) {
  if (!items || !items.length) return null;
  return <div className="vlimits">{items.map((t) => <p className="muted small" key={t}>{t}</p>)}</div>;
}

// shown above an ACCEPTED prediction (or when validation could not be performed)
export function ValidationBanner({ validation }) {
  if (!validation) return null;
  if (!validation.performed) {
    return (
      <Banner kind="warn" title="Image not validated">
        {validation.message} <span className="muted small">({validation.reason})</span>
      </Banner>
    );
  }
  return (
    <div className="card validation validation--ok">
      <p><StateBadge state={validation.state} /> <strong>Image validated</strong></p>
      <p className="muted">{validation.message}</p>
      <Checks validation={validation} />
      <Limitations items={validation.limitations} />
    </div>
  );
}

// ---- the page shown for a rejected / uncertain image: NO disease prediction is displayed ----------------------------------------
export function RejectedResult({ result, photo }) {
  const v = result.validation, g = result.guidance || {};
  const meta = STATE_META[v.state] || { kind: "warn" };
  return (
    <section className="container narrow">
      <p className="crumbs"><Link to="/detect">← Analyse another leaf</Link> · <Link to="/capture">Use the camera</Link></p>
      <div className={`card rejected rejected--${meta.kind}`} data-state={v.state}>
        <p><StateBadge state={v.state} /></p>
        <h1>{g.title || meta.label}</h1>
        <p><strong>No diagnosis is given for this image.</strong> This is not a statement that the plant is healthy or diseased.</p>
        <p>{g.why || v.message}</p>
        <p className="rejected__request">{g.request || "Please submit a clear photograph of a single leaf from a supported crop."}</p>
        {photo && <figure className="rejected__photo"><figcaption className="muted small">Your photo</figcaption><img className="photo photo--small" src={photo} alt="Your uploaded photo" /></figure>}
        <div className="row">
          <Link className="btn" to="/capture">Take another photo</Link>
          <Link className="btn btn--ghost" to="/detect">Upload another photo</Link>
          <Link className="btn btn--ghost" to="/assistant" state={{ initialQuestion: "How should I take a photo of a leaf?" }}>Ask the assistant about photo requirements</Link>
        </div>
      </div>

      {v.state === "UNCERTAIN_PREDICTION" && result.candidates && result.candidates.length > 0 && (
        <div className="card">
          <h2>Possible candidates <span className="badge badge--muted">not confirmed</span></h2>
          <p className="muted small">The model's best guesses, with temperature-scaled scores. They are shown only to help you compare; none is a diagnosis.</p>
          <ul className="candidates">
            {result.candidates.map((c) => (
              <li key={c.raw_label}><strong>{c.plant} — {c.disease}</strong> <span className="muted">calibrated score {f(c.calibrated_score)}</span></li>
            ))}
          </ul>
          {(g.candidate_comparison || []).map((c) => (c.distinguishing_features && c.distinguishing_features.available) ? (
            <div className="cmp__text" key={c.raw_label}>
              <h4>{c.plant} — {c.disease}: how it is told apart (knowledge base)</h4>
              <p>{c.distinguishing_features.text}</p>
              <p className="muted small">Source: {c.distinguishing_features.source.document} › {c.distinguishing_features.source.section}</p>
            </div>
          ) : null)}
        </div>
      )}

      {g.capture_guidance && (
        <div className="card">
          <h2>How to take a photo Plantify can analyse</h2>
          <p className="muted small">{g.capture_guidance.note} Source: {g.capture_guidance.source.document}</p>
          {g.capture_guidance.sections.map((s) => (
            <div key={s.section}><h4>{s.section}</h4><p className="guide__text">{s.text}</p></div>
          ))}
        </div>
      )}

      {g.supported_crops && (
        <details className="card">
          <summary><strong>Supported crops and conditions ({g.supported_crops.length} crops)</strong></summary>
          <p className="muted small">{g.supported_crops_source}</p>
          <ul>{g.supported_crops.map((c) => (
            <li key={c.crop}><strong>{c.crop}</strong>: {c.conditions.length ? c.conditions.join(", ") : "healthy-plant class only"}</li>
          ))}</ul>
        </details>
      )}

      <div className="card">
        <Checks validation={v} />
        <Limitations items={v.limitations} />
        <p className="muted small">{result.disclaimer}</p>
      </div>
    </section>
  );
}
