import { Link, useLocation } from "react-router-dom";
import { Banner, EmptyState, pct } from "../components/widgets.jsx";
import { RejectedResult, STATE_META, StateBadge } from "../components/ValidationPanels.jsx";
import { ExplanationPanel, StructuredGuidance } from "../components/ResultPanels.jsx";
import { QualityAdvicePanel } from "../components/QualityPanel.jsx";
import { CandidateChart, liveProbabilities } from "../components/DetectionReport.jsx";
import { DiseaseInfoButton } from "../components/ExternalLink.jsx";
import { AiVisionCard } from "../components/AiVision.jsx";
import { AccuracyNotions, CitedEvidencePanel, FeedbackForm, ModelComparison, TierCard, UncertainPanel, VerificationPanel } from "../components/AnalysisPanels.jsx";

function loadStored(key) {
  try {
    const raw = sessionStorage.getItem(key);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

// The evidence-checked analysis page. Three outcomes:
//   CONFIRMED  -> crop, disease, confidence, model comparison, evidence, symptoms / treatment / prevention / monitoring with sources
//   UNCERTAIN  -> no diagnosis: why, which models disagree, what to photograph next, safe general care
//   REJECTED   -> no diagnosis at all (re-uses the existing rejected-image page)
//
// Information architecture (one job per block, each figure stated once):
//   header   what was decided: crop, disease, the fused confidence (confirmed results), the photograph
//   tier     how far the evidence goes, with the confidence meter against its thresholds
//   models   what each model said (raw / calibrated score, own rule, evaluation-set accuracy)
//   evidence the retrieved references and cited knowledge-base passages
//   maps     where each model looked
//   guidance symptoms, causes, treatment, prevention (confirmed results only)
//   numbers  what the different figures mean
export default function Analysis() {
  const { state } = useLocation();
  const result = (state && state.result) || loadStored("plantify:analysis");
  const photo = (state && state.preview) || loadStored("plantify:last:photo");
  const file = (state && state.file) || null;

  if (!result) {
    return (
      <section className="container narrow">
        <EmptyState title="No analysis to show" action={{ to: "/detect", label: "Analyse a leaf" }}>
          Choose “Evidence-checked analysis” on the detection page and the result will appear here.
        </EmptyState>
      </section>
    );
  }

  if (result.status === "REJECTED") {
    const adapted = {
      validation: { state: result.state, message: result.verification.summary, limitations: [] },
      guidance: result.guidance, candidates: [], disclaimer: "No diagnosis is given for this image. This is not a statement that the plant is healthy or diseased.",
    };
    return (
      <>
        {result.tier && <section className="container narrow"><TierCard tier={result.tier} showValue={false} /></section>}
        <RejectedResult result={adapted} photo={photo} />
      </>
    );
  }

  const c = result.candidate;
  const confirmed = result.status === "CONFIRMED";
  const probable = !confirmed && result.tier && result.tier.key === "PROBABLE" && c;
  const meta = STATE_META[result.state] || { kind: "warn", label: result.state };
  const labels = Object.keys(result.models[0].per_class_scores);
  const primary = result.models.find((m) => m.key === result.primary_model);
  const fused = Boolean(c && c.model === "fusion");

  return (
    <section className="container">
      <p className="crumbs"><Link to="/detect">← Analyse another leaf</Link> · <Link to="/capture">Use the camera</Link>{result.saved_prediction_id ? <> · <Link to={`/history/${result.saved_prediction_id}`}>Saved to your history{result.image_retained ? " (with photo)" : ""}</Link></> : null}</p>
      <div className="results">
        <div className="results__main">
          <header className="results__head" data-status={result.status}>
            <div className={photo ? "summary summary--photo" : "summary"}>
              {photo && <div className="summary__photo"><img src={photo} alt="Uploaded leaf" /></div>}
              <div>
                <StateBadge state={result.state} />
                {confirmed ? (
                  <>
                    <h1>{c.disease}</h1>
                    <p className="muted">Crop: <strong>{c.crop}</strong></p>
                    <p className="confidence-line">
                      {fused ? "Fused confidence" : "Prediction confidence"}: <strong>{pct(c.prediction_confidence, 1)}</strong>{" "}
                      <span className="muted small">— {fused ? "the fused score of both models for the decided class on this photo; not either model's own score" : `the ${primary.label} score for its predicted class on this photo`}; not accuracy, not severity.</span>
                      {typeof c.confirmation_score === "number" && <span className="muted small"> Confirmation status: <strong>confirmed</strong> (evidence score {pct(c.confirmation_score, 0)}).</span>}
                    </p>
                  </>
                ) : probable ? (
                  <>
                    <h1>Probable: {c.disease}</h1>
                    <p className="muted">Crop: <strong>{c.crop}</strong> · <strong>not confirmed</strong> — a likely answer, not a diagnosis.</p>
                    <p><strong>No diagnosis is given.</strong> {result.verification.summary}</p>
                  </>
                ) : (
                  <>
                    <h1>Not confirmed</h1>
                    <p><strong>No diagnosis is given.</strong> {result.verification.summary}</p>
                  </>
                )}
              </div>
            </div>
          </header>

          <TierCard tier={result.tier} showValue={!confirmed} />
          <Banner kind={meta.kind === "ok" ? "info" : "warn"} title={confirmed ? "Decision support, not a guarantee" : "Why Plantify did not confirm a diagnosis"}>
            {confirmed ? result.verification.summary : "The evidence below is shown so you can see what was checked."}
          </Banner>

          <section className="card" aria-labelledby="live-prob" data-testid="live-confidence-report">
            <h2 id="live-prob">Confidence by candidate</h2>
            <CandidateChart probabilities={liveProbabilities(result)} />
          </section>

          <ModelComparison models={result.models} primary={result.primary_model} fusion={result.fusion} />
          <AiVisionCard predictionId={result.saved_prediction_id} file={file} photoRetained={Boolean(result.image_retained)} />
          {!confirmed && <QualityAdvicePanel advice={result.quality_advice} title="How to improve the photo" />}
          <VerificationPanel verification={result.verification} references={result.visual_references} evidence={result.evidence} candidate={c} />
          {confirmed && result.verification && result.verification.rag_verification_status === "not_applicable" && (
            <details className="acc" data-testid="retrieved-evidence-fold">
              <summary>Passages retrieved from the vector database (same text as the guidance below)</summary>
              <div className="acc__body"><CitedEvidencePanel evidence={result.evidence} /></div>
            </details>
          )}
          {!confirmed && <UncertainPanel uncertain={result.uncertain} candidate={c} />}
          {result.explanations
            ? result.models.map((m) => result.explanations[m.key] && <ExplanationPanel key={m.key} exp={result.explanations[m.key]} modelLabel={`${m.label}${m.key === result.primary_model ? " (primary)" : ""}`} />)
            : result.explanation && <ExplanationPanel exp={result.explanation} modelLabel={primary.label} />}
          {confirmed && <StructuredGuidance guidance={result.recommendations} compact />}
          <AccuracyNotions ctx={result.accuracy_context} imageConfidence={c ? c.prediction_confidence : null} />
          <FeedbackForm result={result} file={file} labels={labels} />
        </div>

        <aside className="results__side">
          <div className="card">
            <h2>Next steps</h2>
            {confirmed && <Link className="btn btn--block" to="/assistant" state={{ contextLabel: c.raw_label, contextName: `${c.crop} — ${c.disease}` }}>Ask the assistant about this</Link>}
            {result.disease_info && (confirmed || probable) && <div className="infolink-wrap"><DiseaseInfoButton info={result.disease_info} tentative={!confirmed} /></div>}
            {result.saved_prediction_id && <Link className="btn btn--ghost btn--block" to={`/history/${result.saved_prediction_id}`}>Open the saved report</Link>}
            <Link className="btn btn--ghost btn--block" to="/capture">Take another photo</Link>
            <Link className="btn btn--ghost btn--block" to="/compare">See model evaluation</Link>
          </div>
          <p className="muted small">Analysis time {result.latency_ms} ms · analysis id {result.analysis_id.slice(0, 8)}</p>
        </aside>
      </div>
    </section>
  );
}
