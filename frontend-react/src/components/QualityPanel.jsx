import { useEffect, useState } from "react";

/* Photo-quality feedback (V6). Three levels are kept visibly apart:
   - "Problem" (blocking): a validated check the prediction pipeline also applies; the photo is likely to be declined.
   - "Worth fixing" (warning): a signal with a MEASURED link to errors; the measured evidence is quoted.
   - "Tips": general photography tips that were NOT found to reduce accuracy; they never block anything.                                     */
export function QualityAdvicePanel({ advice, title = "Photo check", testId = "quality-advice" }) {
  if (!advice) return null;
  const blocking = advice.blocking || [], warnings = advice.warnings || [], tips = advice.tips || [];
  const clean = !blocking.length && !warnings.length && !tips.length;
  const kind = blocking.length ? "is-problem" : warnings.length ? "is-warning" : "is-ok";
  return (
    <div className={`card quality ${kind}`} data-testid={testId} role="status" aria-live="polite">
      <h2>{title}</h2>
      <p className="quality__summary"><strong>{advice.summary}</strong></p>
      {blocking.length > 0 && (
        <ul className="quality__list" aria-label="Problems with the photo">
          {blocking.map((b) => (
            <li key={b.code}><span className="badge badge--danger">Problem</span> <strong>{b.what}</strong><br /><span className="muted">How to fix: {b.how}</span>
              {b.evidence && <><br /><span className="muted small">{b.evidence}</span></>}</li>
          ))}
        </ul>
      )}
      {warnings.length > 0 && (
        <ul className="quality__list" aria-label="Things worth fixing">
          {warnings.map((w) => (
            <li key={w.code}><span className="badge badge--warn">Worth fixing</span> <strong>{w.what}</strong><br /><span className="muted">How: {w.how}</span>
              {w.evidence && <><br /><span className="muted small">{w.evidence}</span></>}</li>
          ))}
        </ul>
      )}
      {tips.length > 0 && (
        <details className="vdetails">
          <summary>General photo tips ({tips.length})</summary>
          <ul className="quality__list">
            {tips.map((t) => <li key={t.code}><strong>{t.what}</strong> {t.how}<br /><span className="muted small">{t.evidence}</span></li>)}
          </ul>
        </details>
      )}
      {clean && <p className="muted small">No problems found in the size, focus or brightness of this photo.</p>}
      <p className="muted small">{advice.limits}</p>
    </div>
  );
}

const SINGLE = ["Checking the photograph", "Running the model", "Checking the result against the safety rules"];
const EVIDENCE = ["Checking the photograph", "Running ViT-B/16 and MobileNetV2", "Fusing the two models and checking the safety rules", "Looking up the knowledge-base evidence"];

/* What the server does during a request, plus the REAL elapsed time. The server answers once at the end, so Plantify cannot know which step is running: no percentage, no ticks and no
   "done" marks are shown (an earlier version advanced a step every 2.5 s on a timer, which implied progress that was not measured). The steps are a description, not a status. */
export function PredictionProgress({ active, mode = "single" }) {
  const steps = mode === "evidence" ? EVIDENCE : SINGLE;
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    if (!active) { setElapsed(0); return undefined; }
    const t0 = Date.now();
    const t = setInterval(() => setElapsed(Math.floor((Date.now() - t0) / 1000)), 1000);
    return () => clearInterval(t);
  }, [active]);
  if (!active) return null;
  return (
    <div className="progress" role="status" aria-live="polite" data-testid="prediction-progress">
      <p><strong>Analysing — {elapsed} s elapsed</strong></p>
      <p className="muted small">The server does these steps in order and answers once, so a percentage is not available:</p>
      <ol className="progress__steps">
        {steps.map((s) => <li key={s}>{s}</li>)}
      </ol>
      <p className="muted small">The first request after start-up is slower because the models are loaded into memory.</p>
    </div>
  );
}
