import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client.js";
import { useAuth } from "../auth/AuthContext.jsx";
import { DiseaseInfoButton } from "./ExternalLink.jsx";
import { Banner, ErrorBanner, Spinner } from "./widgets.jsx";

export const prettyLabel = (l) => (l ? String(l).replace("___", " — ").replace(/_/g, " ").trim() : "");
const words = (v) => String(v || "").replace(/_/g, " ");
const pct1 = (x) => (typeof x === "number" ? `${(x * 100).toFixed(1)} %` : "—");

// What the server says about the three optional AI switches (text chat, photo analysis, history sharing). No key, no endpoint: only model names and limits.
export function useAiStatus(enabled = true) {
  const [status, setStatus] = useState(null);
  const reload = useCallback(() => api.ai.status().then(setStatus).catch(() => setStatus(null)), []);
  useEffect(() => { if (enabled) reload(); }, [enabled, reload]);
  return { status, reload };
}

// ------------------------------------------------------------------------------------------------ consent
export function ConsentPanel({ notice, onAccepted, onCancel }) {
  const [agree, setAgree] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  if (!notice) return null;
  const accept = async () => {
    setBusy(true); setError(null);
    try { await api.ai.giveConsent(notice.version); onAccepted && onAccepted(); } catch (e) { setError(e); } finally { setBusy(false); }
  };
  return (
    <div className="card consent" role="dialog" aria-labelledby="consent-title" data-testid="consent-panel">
      <h3 id="consent-title">{notice.title}</h3>
      <ul>{notice.points.map((p) => <li key={p}>{p}</li>)}</ul>
      <label className="check"><input type="checkbox" checked={agree} onChange={(e) => setAgree(e.target.checked)} /> I understand that the photographs I choose will be processed by an external AI provider, and I agree.</label>
      <div className="row consent__actions">
        <button className="btn" disabled={!agree || busy} onClick={accept}>{busy ? "Saving…" : "Agree and continue"}</button>
        {onCancel && <button className="btn btn--ghost" onClick={onCancel} disabled={busy}>Not now</button>}
      </div>
      <ErrorBanner error={error} />
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ the three labelled parts of a report
const VERDICT_KIND = { agree: "ok", partial: "warn", disagree: "danger", insufficient: "muted", ml_no_result: "muted", ai_outside_scope: "warn", not_comparable: "muted" };
const QUALITY_KIND = { good: "ok", fair: "warn", poor: "danger", unknown: "muted" };

export function QualityIndicator({ q }) {
  if (!q) return null;
  return (
    <div className="aiq" data-testid="ai-quality">
      <span className={`badge badge--${QUALITY_KIND[q.overall] || "muted"}`}>Photo quality: {words(q.overall)}</span>
      {q.lighting !== "unknown" && <span className="badge badge--muted">lighting: {words(q.lighting)}</span>}
      {q.focus !== "unknown" && <span className="badge badge--muted">focus: {words(q.focus)}</span>}
      {q.background !== "unknown" && <span className="badge badge--muted">background: {words(q.background)}</span>}
      {q.multiple_leaves && <span className="badge badge--warn">several leaves in view</span>}
      {q.leaf_clearly_visible === false && <span className="badge badge--danger">leaf not clearly visible</span>}
      {(q.issues || []).length > 0 && <ul className="small">{q.issues.map((i) => <li key={i}>{i}</li>)}</ul>}
    </div>
  );
}

function MlPart({ ml }) {
  return (
    <section className="aipart aipart--ml" aria-labelledby="aip-ml" data-testid="ai-part-ml">
      <h3 id="aip-ml">A. Plantify ML result <span className="badge badge--ok">unchanged</span></h3>
      {!ml || !ml.available ? <p className="muted">The ML models gave no usable class for this photograph{ml && ml.tier_label ? ` (${ml.tier_label})` : ""}.</p> : (
        <>
          <p><strong>{prettyLabel(ml.raw_label)}</strong> — {ml.tier_label || ml.tier_key}. Existing fused confidence: <strong>{pct1(ml.fused_confidence)}</strong> <span className="muted small">(the original score; the AI opinion below does not change it)</span></p>
          {(ml.models || []).length > 0 && <ul className="small">{ml.models.map((m) => <li key={m.label}>{m.label}: {prettyLabel(m.predicted_label) || "—"}</li>)}</ul>}
        </>
      )}
    </section>
  );
}

function AiPart({ a, model }) {
  return (
    <section className="aipart aipart--ai" aria-labelledby="aip-ai" data-testid="ai-part-ai">
      <h3 id="aip-ai">B. AI visual assessment <span className="badge badge--warn">opinion — not a diagnosis</span></h3>
      <p className="muted small">Written by an external AI model ({model}) from this photograph. It is not verified, it is not a laboratory result, and it has no confidence percentage.</p>
      <QualityIndicator q={a.image_quality} />
      {a.summary && <p>{a.summary}</p>}
      {!a.sufficient_for_assessment && <Banner kind="warn" title="The photograph is not enough for an assessment">The AI said it cannot judge a condition from this photograph.</Banner>}
      {a.visible_symptoms.length > 0 && (
        <>
          <h4>Observed symptoms</h4>
          <ul data-testid="ai-symptoms">{a.visible_symptoms.map((s, i) => <li key={i}>{s.symptom}{s.location ? ` — ${s.location}` : ""}{s.severity !== "unclear" ? ` (${s.severity})` : ""}</li>)}</ul>
        </>
      )}
      {a.possible_conditions.length > 0 && (
        <>
          <h4>Possible conditions <span className="muted small">(hypotheses, most plausible first)</span></h4>
          <ul data-testid="ai-conditions">{a.possible_conditions.map((c, i) => <li key={i}><strong>{c.name}</strong> <span className="badge badge--muted">{c.category}</span>{c.visual_evidence ? <><br /><span className="small">Visual evidence: {c.visual_evidence}</span></> : null}</li>)}</ul>
        </>
      )}
      {a.alternative_explanations.length > 0 && <><h4>Alternative explanations</h4><ul>{a.alternative_explanations.map((x) => <li key={x}>{x}</li>)}</ul></>}
      <h4>Diagnostic uncertainty</h4>
      <p data-testid="ai-uncertainty"><span className={`badge badge--${a.uncertainty.level === "low" ? "ok" : a.uncertainty.level === "moderate" ? "warn" : "danger"}`}>{a.uncertainty.level} uncertainty</span> <span className="muted small">(a category, not a probability)</span>{a.uncertainty.explanation ? <><br />{a.uncertainty.explanation}</> : null}</p>
    </section>
  );
}

function ComparisonPart({ c, predictionId }) {
  return (
    <section className="aipart aipart--cmp" aria-labelledby="aip-cmp" data-testid="ai-part-comparison">
      <h3 id="aip-cmp">C. Comparison</h3>
      <p><span className={`badge badge--${VERDICT_KIND[c.verdict] || "muted"}`} data-testid="agreement-indicator">{c.verdict_label}</span> <strong>{c.headline}</strong></p>
      <ul>{c.explanation.map((e) => <li key={e}>{e}</li>)}</ul>
      {c.next_steps.length > 0 && <><h4>What would help</h4><ul data-testid="ai-next-steps">{c.next_steps.map((s) => <li key={s}>{s}</li>)}</ul></>}
      <p className="muted small">{c.caveat}</p>
      {predictionId && <Link className="btn btn--ghost btn--sm" to="/assistant" state={{ reportPredictionId: predictionId, initialQuestion: "Explain why the ML prediction and the AI visual assessment agree or disagree for this detection." }}>Ask the assistant to explain</Link>}
    </section>
  );
}

function Knowledge({ k, title }) {
  if (!k) return null;
  return (
    <details className="acc" data-testid="ai-knowledge">
      <summary>{title}: {k.name}</summary>
      <div className="acc__body">
        <p className="muted small">{k.provenance}</p>
        {k.sections.map((s) => <div key={s.title}><h4>{s.title}</h4><p style={{ whiteSpace: "pre-line" }}>{s.text}</p></div>)}
        {k.disease_info && <DiseaseInfoButton info={k.disease_info} compact />}
      </div>
    </details>
  );
}

export function AssessmentView({ report, predictionId }) {
  return (
    <div className="aiview" data-testid="ai-assessment">
      <MlPart ml={report.ml_result} />
      <AiPart a={report.ai_assessment} model={report.model} />
      <ComparisonPart c={report.comparison} predictionId={predictionId} />
      <h3>Retrieved information <span className="badge badge--ok">verified source text</span></h3>
      <p className="muted small">Verbatim text from the Plantify knowledge base — separate from the AI's interpretation above.</p>
      <Knowledge k={report.knowledge && report.knowledge.ml_class} title="About the ML class" />
      <Knowledge k={report.knowledge && report.knowledge.ai_class} title="About the AI's class" />
      {!(report.knowledge && (report.knowledge.ml_class || report.knowledge.ai_class)) && <p className="muted small">No knowledge-base page matches the classes involved.</p>}
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ the card on the detection-result page
export function AiVisionCard({ predictionId, file, photoRetained }) {
  const { user } = useAuth();
  const { status, reload } = useAiStatus(Boolean(user));
  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [needConsent, setNeedConsent] = useState(false);
  const [picked, setPicked] = useState(null);
  const loaded = useRef(null);
  const image = status && status.image;

  useEffect(() => {
    if (!user || !predictionId || !image || !image.enabled || loaded.current === predictionId) return;
    loaded.current = predictionId;
    api.ai.savedReport(predictionId).then(setReport).catch(() => {});
  }, [user, predictionId, image]);

  const photo = async () => {
    if (file) return file;
    if (picked) return picked;
    if (photoRetained && predictionId) {
      const r = await fetch(api.me.predictionImageUrl(predictionId), { credentials: "include" });
      if (r.ok) return new File([await r.blob()], "photo.jpg", { type: "image/jpeg" });
    }
    return null;
  };

  const run = async () => {
    setError(null);
    const f = await photo();
    if (!f) { setError("Choose the photograph again: this page no longer holds it."); return; }
    setBusy(true);
    try { setReport(await api.ai.analyzePhoto(f, predictionId)); reload(); } catch (e) { setError(e); } finally { setBusy(false); }
  };
  const start = () => { if (image.consent && image.consent.granted) run(); else setNeedConsent(true); };
  const withdraw = async () => { try { await api.ai.withdrawConsent(); reload(); } catch (e) { setError(e); } };

  if (!user) return null;
  return (
    <section className="card aicard" aria-labelledby="aicard-title" data-testid="ai-vision-card">
      <h2 id="aicard-title">AI visual assessment <span className="badge badge--warn">optional · external AI</span></h2>
      {!image && <p className="muted small">Checking whether AI photo analysis is available…</p>}
      {image && !image.enabled && <p className="muted" data-testid="ai-vision-off">AI photo analysis is switched off on this server{image.misconfigured ? " (it is not configured correctly)" : ""}. Your ML result above is complete without it.</p>}
      {image && image.enabled && (
        <>
          <p className="muted">A second, independent opinion: an AI model ({image.model}) looks at your photograph and describes the visible symptoms. It is shown <strong>next to</strong> the ML result and never changes it. It is not a diagnosis.</p>
          {!predictionId && <Banner kind="info" title="Save this result to compare">The AI opinion can be compared with the ML result once the detection is saved to your history.</Banner>}
          {predictionId && !report && !needConsent && (
            <div>
              {!file && !photoRetained && <label className="small">Choose the same photograph again: <input type="file" accept="image/jpeg,image/png,image/webp" onChange={(e) => setPicked(e.target.files && e.target.files[0])} data-testid="ai-file" /></label>}
              <p><button className="btn" onClick={start} disabled={busy} data-testid="ai-run">{busy ? "Asking the AI…" : "Get AI visual assessment"}</button></p>
              <p className="muted small">This sends the photograph to an external AI provider. {image.consent && image.consent.granted ? "You agreed to this earlier." : "You will be asked to agree first."} Up to {image.limits.daily_per_user} per day.</p>
            </div>
          )}
          {needConsent && <ConsentPanel notice={image.consent_notice} onAccepted={() => { setNeedConsent(false); reload(); run(); }} onCancel={() => setNeedConsent(false)} />}
          {busy && <Spinner label="Asking the AI model — this can take up to a minute…" />}
          <ErrorBanner error={error} />
          {error && <p className="small muted">Your ML result is unaffected.</p>}
          {report && <AssessmentView report={report} predictionId={predictionId} />}
          {report && !busy && <p><button className="btn btn--ghost btn--sm" onClick={start}>Run it again</button></p>}
          {image.consent && image.consent.granted && <p className="small"><button className="link" onClick={withdraw}>Withdraw my consent to send photographs</button></p>}
        </>
      )}
    </section>
  );
}
