import { Link } from "react-router-dom";
import { DiseaseInfoButton } from "./ExternalLink.jsx";
import Icon from "./Icon.jsx";
import { ProbabilityChart } from "./InsightCharts.jsx";
import { TIER_META, TierBadge, fmtPct, when } from "./tier.jsx";
import { Banner, ConfidenceBar, RichText } from "./widgets.jsx";

const nice = (raw) => String(raw || "").replace(/___/g, " — ").replace(/_/g, " ");

// Candidate chart: the class probabilities the pipeline really returned. `probabilities` has the shape of GET /api/me/predictions/<id>/report -> probabilities.
// A result saved before the full distribution was stored shows only the per-model top-3 that WERE stored, and says so. Nothing is filled in.
export function CandidateChart({ probabilities }) {
  if (!probabilities || !probabilities.available) {
    return <p className="muted" data-testid="no-probabilities">{(probabilities && probabilities.meaning) || "No class probabilities are available for this result."}</p>;
  }
  const hasMain = probabilities.items && probabilities.items.length > 0;
  return (
    <div className="candidates">
      {hasMain && (
        <ProbabilityChart title={probabilities.source === "decision_distribution" ? "Most probable candidates (the decision's own probabilities)" : "Reported probability"} items={probabilities.items.map((i) => ({ label: i.label, probability: i.probability }))}
          other={probabilities.other_probability} otherLabel={probabilities.n_classes ? `All other ${probabilities.n_classes - probabilities.items.length} classes combined` : "All other classes"} caption={probabilities.meaning} />
      )}
      {(probabilities.by_model || []).length > 0 && (
        <div className="candidates__models">
          <h3 className="subhead">What each model scored (top candidates)</h3>
          <div className="candidates__grid">
            {probabilities.by_model.map((m) => (
              <ProbabilityChart key={m.key} testId={`model-chart-${m.key}`} title={m.label || m.key} items={m.items.map((i) => ({ label: i.label || nice(i.raw_label), probability: i.probability ?? i.raw_score }))} topIsDecision={false} />
            ))}
          </div>
          {!hasMain && <p className="muted small">{probabilities.meaning}</p>}
        </div>
      )}
    </div>
  );
}

// A live analysis result (POST /api/disease/analyze) -> the same probabilities shape.
export function liveProbabilities(result) {
  const pr = result && result.probabilities;
  const by_model = (result && result.models || []).map((m) => ({ key: m.key, label: m.label, items: (m.top3 || []).map((t) => ({ raw_label: t.raw_label, label: `${t.plant} — ${t.disease}`, probability: t.calibrated_score })) })).filter((m) => m.items.length);
  if (!pr && by_model.length === 0) return { available: false, meaning: "No class probabilities exist for this result." };
  return {
    available: true, source: pr ? "decision_distribution" : "model_top3_only", basis: pr && pr.basis, n_classes: pr && pr.n_classes, other_probability: pr ? pr.other_probability : null,
    items: pr ? pr.items.map((i) => ({ ...i, label: `${i.crop} — ${i.disease}` })) : [], by_model, meaning: pr ? pr.meaning : "Only the per-model top-3 scores are available for this result.",
  };
}

// ------------------------------------------------------------------------------------------------ the full report of one saved detection
export function ReportView({ report, onRemove }) {
  const tier = report.tier || {};
  const meta = TIER_META[report.tier.key] || { kind: "muted" };
  const detected = report.crop ? `${report.crop} — ${report.is_healthy ? "healthy" : report.disease}` : null;
  const confirmed = report.tier.key === "CONFIRMED";
  return (
    <article className="report" data-testid="detection-report" data-report-id={report.id}>
      <div className={`card report__head detail--${meta.kind}`}>
        <div className="report__top">
          <div className="report__title">
            <TierBadge tier={report.tier.key} />
            <h1>{report.crop ? (report.is_healthy ? `${report.crop} — healthy` : report.disease) : "No diagnosis was made"}</h1>
            <p className="muted">{report.crop ? <>Crop: <strong>{report.crop}</strong></> : "The photograph was not suitable for analysis."}</p>
            <ul className="facts report__facts">
              <li><b>Prediction status</b>{tier.label || report.status}</li>
              <li><b>Detected</b>{when(report.created_at)}</li>
              {report.filename && <li><b>File name</b>{report.filename}</li>}
              {report.processing_ms != null && <li><b>Processing time</b>{Math.round(report.processing_ms)} ms</li>}
            </ul>
          </div>
          <div className="report__photo">
            {report.image.retained ? <img className="detail__photo" src={report.image.url} alt="The leaf photograph you kept for this detection" /> :
              <div className="report__nophoto" role="note"><Icon name="image" size={28} /><span>No photograph stored</span><small>Photographs are kept only if you turn on image retention in Settings.</small></div>}
          </div>
        </div>
        {report.confidence != null && (
          <div className="report__conf">
            <p className="report__confnum"><span>{fmtPct(report.confidence, 1)}</span> <small>confidence score</small></p>
            <ConfidenceBar value={report.confidence} low={!confirmed} />
            <p className="muted small">{report.confidence_meaning}.{typeof tier.confirmation_threshold === "number" ? ` Confirmation threshold: ${fmtPct(tier.confirmation_threshold, 0)}.` : ""}</p>
          </div>
        )}
        {tier.headline && <p><strong>{tier.headline}</strong> {tier.meaning}</p>}
      </div>

      <section className="card" aria-labelledby="rep-prob">
        <h2 id="rep-prob">Confidence by candidate</h2>
        <CandidateChart probabilities={report.probabilities} />
      </section>

      {report.model_outputs.length > 0 && (
        <section className="card" aria-labelledby="rep-models">
          <h2 id="rep-models">Model output</h2>
          <div className="table-wrap"><table className="table" data-testid="model-output-table">
            <thead><tr><th>Model</th><th>Predicted class</th><th>Score (raw)</th><th>Score (calibrated)</th><th>Agrees with decision</th></tr></thead>
            <tbody>{report.model_outputs.map((m, i) => (
              <tr key={i}><td><strong>{m.label || m.key}</strong></td><td className="wrap">{m.predicted || nice(m.predicted_label) || "—"}</td><td>{fmtPct(m.confidence, 1)}</td><td>{fmtPct(m.calibrated_confidence, 1)}</td>
                <td>{m.agrees_with_decision == null ? "—" : m.agrees_with_decision ? "yes" : "no"}</td></tr>))}</tbody>
          </table></div>
          {report.fusion && (
            <p className="muted small">Decision: fusion of the calibrated scores{report.fusion.weights ? ` (${Object.entries(report.fusion.weights).map(([k, w]) => `${k} ${w}`).join(", ")})` : ""}; fused confidence {fmtPct(report.fusion.fused_confidence, 1)}
              {typeof report.fusion.threshold === "number" ? `, confirmation threshold ${fmtPct(report.fusion.threshold, 0)}` : ""}.{report.fusion.models_disagree ? " The models named different classes." : ""}</p>
          )}
          <p className="muted small">Scores are the models’ own outputs for this photograph, not accuracy and not severity.</p>
        </section>
      )}

      {report.verification && report.verification.summary && (
        <section className="card"><h2>Verification</h2><p>{report.verification.summary}</p>
          {Array.isArray(report.verification.reasons) && report.verification.reasons.length > 0 && <ul className="reasons">{report.verification.reasons.map((x, i) => <li key={i}>{x}</li>)}</ul>}</section>
      )}

      <section className="card" aria-labelledby="rep-next">
        <h2 id="rep-next">Recommended next steps</h2>
        {report.next_steps.note && <Banner kind={report.next_steps.kind === "confirmed" ? "info" : "warn"}>{report.next_steps.note}</Banner>}
        {report.next_steps.items.length === 0 ? <p className="muted">The knowledge base has no further text for this result.</p> : (
          <div className="report__steps">
            {report.next_steps.items.map((s, i) => (
              <details key={i} className="acc" open={i < 2}>
                <summary>{s.title}</summary>
                <div className="acc__body"><RichText text={s.text} /><p className="muted small">From: {s.origin}{s.source ? ` — ${s.source}` : ""}</p></div>
              </details>
            ))}
          </div>
        )}
        {report.disease_info && (confirmed || report.tier.key === "PROBABLE") && <div style={{ marginTop: "1rem" }}><DiseaseInfoButton info={report.disease_info} tentative={!confirmed} /></div>}
      </section>

      <div className="row report__actions">
        <span className="report__actionlist">
          {report.raw_label ? <Link className="btn" to="/assistant" state={{ contextLabel: report.raw_label, contextName: detected }}><Icon name="assistant" size={18} />Ask the assistant about this</Link> : null}
          <button className="btn btn--ghost" onClick={() => window.print()}><Icon name="print" size={18} />Print / save as PDF</button>
          <Link className="btn btn--ghost" to="/analytics"><Icon name="chart" size={18} />My analytics</Link>
        </span>
        {onRemove && <button className="btn btn--ghost btn--danger" onClick={onRemove}><Icon name="trash" size={18} />Remove from history</button>}
      </div>
    </article>
  );
}
