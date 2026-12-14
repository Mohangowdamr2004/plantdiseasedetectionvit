import { Link, useLocation } from "react-router-dom";
import { Banner, EmptyState, pct } from "../components/widgets.jsx";
import { QualityAdvicePanel } from "../components/QualityPanel.jsx";
import { RejectedResult, ValidationBanner } from "../components/ValidationPanels.jsx";
import { CandidateChart } from "../components/DetectionReport.jsx";
import { DiseaseInfoButton } from "../components/ExternalLink.jsx";
import { ComparisonPanel, ConfidenceBlock, ExplanationPanel, StructuredGuidance } from "../components/ResultPanels.jsx";

function loadStored(key) {
  try {
    const raw = sessionStorage.getItem(key);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

// Fallback for results saved by an older version of the app (no structured guidance in the payload).
const LEGACY_SECTIONS = [
  ["description", "About this condition"], ["symptoms", "Symptoms"], ["cause", "Cause"], ["environmental_conditions", "Favourable conditions"],
  ["immediate_action", "What to do now"], ["treatment", "Treatment"], ["prevention", "Prevention"], ["can_it_spread", "Can it spread?"],
  ["when_to_consult_expert", "When to consult an expert"],
];

export default function Results() {
  const { state } = useLocation();
  const result = (state && state.result) || loadStored("plantify:last");
  const photo = (state && state.preview) || loadStored("plantify:last:photo");

  if (!result) {
    return (
      <section className="container narrow">
        <EmptyState title="No result to show" action={{ to: "/detect", label: "Analyse a leaf" }}>
          Run a detection first and the result will appear here.
        </EmptyState>
      </section>
    );
  }

  // a rejected / uncertain image has NO prediction: show the dedicated no-diagnosis page, never a disease name
  if (result.validation && result.validation.performed && !result.validation.accepted) {
    return (
      <>
        <RejectedResult result={result} photo={photo} />
        {result.quality_advice && <section className="container narrow"><QualityAdvicePanel advice={result.quality_advice} title="How to improve the photo" /></section>}
      </>
    );
  }

  const p = result.prediction;
  const rec = result.recommendation || {};
  const exp = result.explanation;

  return (
    <section className="container">
      <p className="crumbs"><Link to="/detect">← Analyse another leaf</Link> · <Link to="/capture">Use the camera</Link>{result.saved_prediction_id ? <> · <Link to={`/history/${result.saved_prediction_id}`}>Saved to your history{result.image_retained ? " (with photo)" : ""}</Link></> : null}</p>
      <div className="results">
        <div className="results__main">
          <header className="results__head">
            <span className={`badge ${p.is_healthy ? "badge--ok" : "badge--warn"}`}>{p.is_healthy ? "Healthy" : "Disease detected"}</span>
            <h1>{p.disease}</h1>
            <p className="muted">Crop: <strong>{p.plant}</strong></p>
            <ConfidenceBlock result={result} />
          </header>

          <ValidationBanner validation={result.validation} />

          {result.model.role === "reference" && (
            <Banner kind="warn" title="Third-party reference model">
              This prediction came from a checkpoint that was NOT trained in this project (a fine-tune of a third-party model). It is
              shown for comparison only; its training data and any overlap with the Plantify test split are unknown.
            </Banner>
          )}

          {result.low_confidence && (
            <Banner kind="warn" title="Low prediction confidence">
              The model's score for its predicted class is below {pct(result.confidence_threshold, 0)}. Retake the photo (one leaf, good
              light, in focus) or try another model before acting on this result.
            </Banner>
          )}

          <section className="card" aria-labelledby="single-prob">
            <h2 id="single-prob">Confidence by candidate</h2>
            <CandidateChart probabilities={{ available: true, source: "model_top3_only", items: [], by_model: [{ key: result.model.key, label: result.model.label, items: result.top_k.map((k) => ({ label: `${k.plant} — ${k.disease}`, probability: k.confidence })) }], meaning: "The model’s own scores for its most probable classes (a single-model prediction, no confirmation step)." }} />
          </section>

          <ComparisonPanel comparison={result.comparison} photo={photo} />
          <ExplanationPanel exp={exp} modelLabel={result.model.label} />

          <div className="card">
            <h2>Top predictions</h2>
            <table className="table">
              <thead><tr><th>#</th><th>Crop</th><th>Condition</th><th>Model score</th></tr></thead>
              <tbody>
                {result.top_k.map((k, i) => (
                  <tr key={k.raw_label}><td>{i + 1}</td><td>{k.plant}</td><td>{k.disease}</td><td>{pct(k.confidence, 2)}</td></tr>
                ))}
              </tbody>
            </table>
            <p className="muted">
              Model: <strong>{result.model.label}</strong> · {result.inference_ms} ms on {result.device}
            </p>
          </div>

          {result.structured_guidance ? (
            <StructuredGuidance guidance={result.structured_guidance} />
          ) : rec.available ? (
            <>
              {LEGACY_SECTIONS.filter(([k]) => rec[k]).map(([k, title]) => (
                <div className="card" key={k}><h2>{title}</h2><p>{rec[k]}</p></div>
              ))}
              {rec.disclaimer && <p className="muted">{rec.disclaimer}</p>}
              {rec.sources && rec.sources.length > 0 && <p className="muted small">Sources: {rec.sources.join(" · ")}</p>}
            </>
          ) : (
            <Banner kind="info" title="No guidance available">The knowledge base has no entry for this class.</Banner>
          )}
        </div>

        <aside className="results__side">
          {photo && !result.comparison && (
            <div className="card"><h2>Your photo</h2><img className="photo" src={photo} alt="Uploaded leaf" /></div>
          )}
          <div className="card">
            <h2>Next steps</h2>
            <Link className="btn btn--block" to="/assistant" state={{ contextLabel: p.raw_label, contextName: `${p.plant} — ${p.disease}` }}>
              Ask the assistant about this
            </Link>
            {result.disease_info && <div className="infolink-wrap"><DiseaseInfoButton info={result.disease_info} tentative /></div>}
            <Link className="btn btn--ghost btn--block" to="/history">View history</Link>
          </div>
          <p className="muted small">{result.disclaimer}</p>
        </aside>
      </div>
    </section>
  );
}
