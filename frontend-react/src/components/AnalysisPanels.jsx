import { useEffect, useState } from "react";
import { api } from "../api/client.js";
import { Banner, ErrorBanner, Spinner, pct } from "./widgets.jsx";

// RAG / evidence verification status: how well the independent evidence supports the model's prediction. NOT a probability, NOT accuracy.
export const RAG_STATUS = {
  verified: { label: "Verified by evidence", kind: "ok" },
  partially_verified: { label: "Partly supported — provisional only", kind: "warn" },
  evidence_disagrees: { label: "Evidence disagrees with the prediction", kind: "err" },
  insufficient_evidence: { label: "Insufficient evidence", kind: "warn" },
  not_applicable: { label: "No diagnosis was made", kind: "muted" },
};

const short = (h) => (h ? `${h.slice(0, 10)}…${h.slice(-6)}` : "n/a");
const nice = (raw) => String(raw || "").replace(/___/g, " — ").replace(/_/g, " ");

export function RagStatusBadge({ status }) {
  const m = RAG_STATUS[status] || { label: status, kind: "muted" };
  return <span className={`badge state state--${m.kind}`} data-rag-status={status}>{m.label}</span>;
}

// ---------------------------------------------------------------------------------------------------------------- model comparison
export function ModelComparison({ models, primary, fusion }) {
  if (!models || !models.length) return null;
  const nameOf = (k) => (models.find((m) => m.key === k) || {}).label || k;
  // The accuracy column is named after the evaluation set the backend reports for each model: a development set is never called "held-out test" or "independent".
  const splits = models.map((m) => (m.held_out_test_accuracy && m.held_out_test_accuracy.split) || "").filter(Boolean);
  const accHeader = splits.length && splits.every((s) => /development|not independent/i.test(s)) ? "Development-set accuracy (not independent)" : "Evaluation-set accuracy";
  return (
    <div className="card" data-testid="model-comparison">
      <h2>Model comparison <span className="badge badge--muted">{models.length} trained models</span></h2>
      <p className="muted small">
        Each model looked at your photo independently. <strong>Raw score</strong> is the model's softmax output for its own top class on this photo. <strong>Calibrated score</strong> is the
        same output after temperature scaling, and it is the value the model's own confidence rule is checked against. <strong>{accHeader}</strong> is how often the model was right on its
        evaluation set, not on this photograph. These are different things, and none of them is severity.
      </p>
      {fusion && (
        <div className={`banner banner--${fusion.models_disagree ? "warn" : "info"}`} data-testid="fusion-summary" role="status">
          <strong>{fusion.models_disagree ? "The two models predict different classes." : "Both models predict the same class."}</strong>{" "}
          {fusion.models_disagree
            ? Object.entries(fusion.individual_predictions).map(([k, v]) => `${nameOf(k)}: ${nice(v)}`).join("; ") + ". "
            : ""}
          The decision is <strong>not</strong> either model's own score: it uses a validated log-linear fusion of the two calibrated models ({Object.entries(fusion.weights).map(([k, w]) => `${nameOf(k)} ${w}`).join(", ")}){fusion.crop_views && fusion.crop_views.length > 0 && <>, each looking at the whole photograph and {fusion.crop_views.length === 1 ? "one centre crop" : `${fusion.crop_views.length} centre crops`} ({fusion.crop_views.map((v) => `${Math.round(v * 100)} %`).join(", ")})</>}.
          {" "}Fused class: <strong>{nice(fusion.candidate)}</strong>; the fused confidence is shown once, in the confidence meter at the top of this page.
          <span className="muted small"> Weights and threshold were fitted on development data only; that evidence is not an independent test.</span>
        </div>
      )}
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr><th>Model</th><th>Crop</th><th>Condition</th><th>Raw score</th><th>Calibrated score</th><th>{fusion ? "Agrees with the fused decision?" : "Agrees with primary?"}</th><th>{accHeader}</th><th>Own confidence rule (on the calibrated score)</th></tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.key} data-model={m.key}>
                <td><strong>{m.label}</strong>{m.key === primary && <span className="badge badge--ok">primary</span>}</td>
                <td>{m.predicted_crop}</td>
                <td>{m.predicted_disease}</td>
                <td title="Softmax output of the model for its top class (not calibrated)">{pct(m.confidence, 1)}</td>
                <td title="Temperature-scaled score; this is the value the model's own confidence rule is evaluated on">{typeof m.calibrated_confidence === "number" ? pct(m.calibrated_confidence, 1) : "n/a"}</td>
                <td>{(m.agrees_with_decision ?? m.agrees_with_primary) ? <span className="badge badge--ok">agrees</span> : <span className="badge badge--warn">disagrees</span>}</td>
                <td title={m.held_out_test_accuracy ? m.held_out_test_accuracy.meaning : ""}>{m.held_out_test_accuracy ? pct(m.held_out_test_accuracy.value, 2) : "n/a"}
                  {m.held_out_test_accuracy && m.held_out_test_accuracy.n_images ? <small>{m.held_out_test_accuracy.n_images.toLocaleString()} images{m.held_out_test_accuracy.split ? `; ${m.held_out_test_accuracy.split}` : ""}</small> : null}</td>
                <td title="This model's own single-model confidence threshold, compared with its calibrated score; the decision of the analysis is the fused rule">{m.own_confidence_rule ? (m.own_confidence_rule.met ? "met" : "not met") + ` (calibrated score ≥ ${pct(m.own_confidence_rule.threshold, 1)})` : "n/a"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <details className="vdetails">
        <summary>Checkpoint versions and SHA-256</summary>
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Model</th><th>Version</th><th>Checkpoint SHA-256</th></tr></thead>
            <tbody>{models.map((m) => <tr key={m.key}><td>{m.label}</td><td>{m.version}</td><td><code title={m.checkpoint_sha256}>{short(m.checkpoint_sha256)}</code></td></tr>)}</tbody>
          </table>
        </div>
      </details>
      {models.map((m) => (
        <details className="vdetails" key={m.key}>
          <summary>{m.label}: score for every one of the {Object.keys(m.per_class_scores).length} classes</summary>
          <p className="muted small">{m.score_meaning}</p>
          <ol className="scores small">
            {Object.entries(m.per_class_scores).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
              <li key={k}>{nice(k)} — {pct(v, 2)}</li>
            ))}
          </ol>
        </details>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------- evidence verification
export function VerificationPanel({ verification, references, evidence, candidate }) {
  if (!verification || verification.rag_verification_status === "not_applicable") return null;
  const c = verification.checks || {};
  const agree = c.model_agreement, vis = c.visual_references, kb = c.knowledge_base;
  return (
    <div className="card" data-testid="verification-panel">
      <h2>Evidence verification <RagStatusBadge status={verification.rag_verification_status} /></h2>
      <p>{verification.summary}</p>
      <p className="muted small">
        Retrieval over reference photographs and the knowledge base only <em>checks</em> the model's prediction. It does not classify the photo, never replaces the prediction with
        a retrieved disease, and does not change any model.
      </p>
      <ul className="checks">
        {agree && <li><strong>Model agreement:</strong> {agree.n_agree} of {agree.of} trained models predict {candidate ? nice(candidate.raw_label) : "the same class"}
          {agree.disagreeing_models.length > 0 && <> — disagreeing: {agree.disagreeing_models.map((m) => `${m.label} (${m.predicted_crop} — ${m.predicted_disease})`).join("; ")}</>}</li>}
        {vis && <li><strong>Similar reference photographs:</strong> {pct(vis.share_for_candidate, 0)} of the {vis.k} most similar reference photographs (index of {vis.reference_index_size}) carry the predicted label
          {vis.leading_reference_label && vis.leading_reference_label !== (candidate && candidate.raw_label) && <> — the leading label among them is {nice(vis.leading_reference_label)}</>}</li>}
        {kb && <li><strong>Knowledge base:</strong> {kb.evidence_available ? "passages for the predicted condition were retrieved (cited below)" : "no passage found for the predicted condition"}</li>}
        {c.tier && <li><strong>Photograph type:</strong> {c.tier}</li>}
      </ul>
      {verification.reason_text && verification.reason_text.length > 0 && (
        <ul className="reasons">{verification.reason_text.map((t) => <li key={t}>{t}</li>)}</ul>
      )}

      {references && references.length > 0 && (
        <>
          <h3>Most similar reference photographs</h3>
          <ul className="refs" aria-label="Similar reference photographs">
            {references.map((r) => (
              <li key={r.ref_id} className={r.matches_candidate ? "is-match" : ""}>
                <img src={api.assetUrl(r.thumbnail_url)} alt={`Reference photograph: ${r.plant} — ${r.disease}`} loading="lazy" width="96" height="96" />
                <span><strong>{r.plant} — {r.disease}</strong></span>
                <span className="muted small">similarity {r.similarity.toFixed(3)} · {r.source === "lab" ? "laboratory" : "real-world"} · {r.dataset} · {r.license}</span>
              </li>
            ))}
          </ul>
        </>
      )}

      <EvidencePassages evidence={evidence} />
    </div>
  );
}

// The cited knowledge-base passages (verbatim, with source file and section).
function EvidencePassages({ evidence }) {
  if (!(evidence && evidence.passages && evidence.passages.length > 0)) return null;
  return (
    <>
      <h3>Knowledge-base evidence</h3>
      <p className="muted small">{evidence.note}</p>
      {evidence.passages.map((p) => (
        <blockquote className="evidence" key={p.aspect} data-aspect={p.aspect}>
          <strong>{p.section}</strong>
          <p>{p.text}</p>
          <cite className="muted small">Source: {p.document} › {p.section}</cite>
        </blockquote>
      ))}
    </>
  );
}

// Profiles without reference-photograph verification (v3: `rag_verification_status: not_applicable`) still show the cited knowledge-base passages of a CONFIRMED result.
export function CitedEvidencePanel({ evidence }) {
  if (!(evidence && evidence.passages && evidence.passages.length > 0)) return null;
  return (
    <div className="card" data-testid="cited-evidence">
      <h2>Where this information comes from</h2>
      <EvidencePassages evidence={evidence} />
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------- uncertain result

// V7: the five user-facing result tiers in plain language (the backend `tier` object). A tier explains the verdict; it never changes it.
const TIER_STEPS = [["CONFIRMED", "Confirmed"], ["PROBABLE", "Probable"], ["UNCERTAIN", "Uncertain"], ["UNSUPPORTED", "Unsupported crop?"], ["UNSUITABLE", "Unsuitable image"]];
// Fused confidence against the two thresholds that decide the tier. The number itself is printed once (page header); here the fill and the marks are the visual, and the
// accessible name carries the same value, so the page never states one figure in several competing places.
export function ConfidenceMeter({ value, confirm, probable, showValue = false }) {
  const w = (v) => `${Math.max(0, Math.min(1, v)) * 100}%`;
  const f = (v) => `${(v * 100).toFixed(1)}%`;
  const edge = (v) => (v >= 0.78 ? "is-end" : v <= 0.22 ? "is-start" : "");     // keep a threshold label inside the card when its mark is near an edge
  return (
    <div data-testid="confidence-meter">
      {showValue && <p className="confidence-line"><strong>Fused confidence: {f(value)}</strong></p>}
      <div className="meter" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Number((value * 100).toFixed(1))}
        aria-label={`Fused confidence ${f(value)}; confirmed from ${f(confirm)}${probable != null ? `, probable from ${f(probable)} when both models agree` : ""}`}>
        <div className={`meter__fill ${value < confirm ? "is-below" : ""}`} style={{ width: w(value) }} />
        {probable != null && <div className={`meter__mark ${edge(probable)}`} style={{ left: w(probable) }}><span>probable {f(probable)}</span></div>}
        <div className={`meter__mark ${edge(confirm)}`} style={{ left: w(confirm) }}><span style={probable != null && Math.abs(confirm - probable) < 0.12 ? { top: "-1.6em", paddingTop: 0 } : undefined}>confirmed {f(confirm)}</span></div>
      </div>
      <p className="muted small">Fused confidence is a model score, not a guarantee, not accuracy and not severity.</p>
    </div>
  );
}

export function TierCard({ tier, showValue = false }) {
  if (!tier) return null;
  return (
    <div className={`card tier tier--${tier.kind}`} data-testid="tier-card" data-tier={tier.key}>
      <ol className="tier__steps" aria-label="Result tiers">
        {TIER_STEPS.map(([k, label]) => <li key={k} className={k === tier.key ? "is-current" : ""} aria-current={k === tier.key ? "step" : undefined}>{label}</li>)}
      </ol>
      <h2 className="tier__title">{tier.label}</h2>
      <p className="tier__headline"><strong>{tier.headline}</strong></p>
      <p>{tier.meaning}</p>
      {typeof tier.fused_confidence === "number" && typeof tier.confirmation_threshold === "number" && (
        <ConfidenceMeter showValue={showValue} value={tier.fused_confidence} confirm={tier.confirmation_threshold} probable={typeof tier.probable_threshold === "number" ? tier.probable_threshold : null} />
      )}
    </div>
  );
}

export function UncertainPanel({ uncertain, candidate }) {
  if (!uncertain) return null;
  return (
    <div className="card uncertain" data-testid="uncertain-panel">
      <h2>No diagnosis is confirmed</h2>
      <p>
        Plantify cannot confirm a diagnosis for this photograph.
        {candidate && <> {candidate.model === "fusion" ? "The two models' fused best guess" : "The primary model's best guess"} was <strong>{candidate.crop} — {candidate.disease}</strong>, but that is only a guess.</>}
      </p>
      <h3>Why</h3>
      <ul>{uncertain.why.map((t) => <li key={t}>{t}</li>)}</ul>

      {uncertain.models_that_disagree.length > 0 && (
        <>
          <h3>Models that disagree with the {candidate && candidate.model === "fusion" ? "fused decision" : "primary model"}</h3>
          <ul>{uncertain.models_that_disagree.map((m) => <li key={m.key}><strong>{m.label}</strong> predicts {m.predicted_crop} — {m.predicted_disease}</li>)}</ul>
        </>
      )}

      {uncertain.measured_reliability_of_agreement && (
        <Banner kind="info" title="How reliable is agreement on real-world photographs?">{uncertain.measured_reliability_of_agreement.statement}</Banner>
      )}

      {uncertain.candidate_comparison.length > 0 && (
        <>
          <h3>How the candidate conditions are told apart (knowledge base)</h3>
          {uncertain.candidate_comparison.map((c) => (
            <div className="cmp__text" key={c.raw_label}>
              <h4>{c.plant} — {c.disease} <span className="badge badge--muted">not confirmed</span> <span className="muted small">{c.role}</span></h4>
              {["symptoms", "distinguishing_features", "warning_signs", "when_to_consult_an_expert"].map((k) => c[k] && (
                <p key={k}><strong>{k.replace(/_/g, " ")}:</strong> {c[k].text}<br /><span className="muted small">Source: {c[k].source.document} › {c[k].source.section}</span></p>
              ))}
            </div>
          ))}
        </>
      )}

      <h3>What would help</h3>
      {uncertain.additional_photographs_needed.map((s) => <div key={s.section}><h4>{s.section}</h4><p className="guide__text">{s.text}</p></div>)}

      <h3>Safe general plant care meanwhile</h3>
      <ul>{uncertain.safe_plant_care.map((t) => <li key={t}>{t}</li>)}</ul>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------- three different notions
// The stored headline contains one sentence about the one-time sealed grape-only check of an earlier model version. It must never read as Plantify's overall accuracy, so it is separated and labelled.
const SEALED_SENTENCE = /On the sealed locked test.*?could not be evaluated\./;
export function splitSealedSentence(headline) {
  const m = typeof headline === "string" ? headline.match(SEALED_SENTENCE) : null;
  if (!m) return { main: headline, sealed: null };
  return { main: headline.replace(m[0], "").replace(/\s{2,}/g, " ").trim(), sealed: m[0] };
}

export function AccuracyNotions({ ctx, imageConfidence }) {
  if (!ctx) return null;
  const ext = ctx.external_field_evaluation;
  const { main: headlineMain, sealed: headlineSealed } = splitSealedSentence(ext && ext.available ? ext.headline : null);
  return (
    <div className="card notions" data-testid="accuracy-notions">
      <h2>Three different things — do not mix them up</h2>
      <div className="grid grid--3">
        <div>
          <h3>1 · Model evaluation accuracy</h3>
          <p className="muted small">
            {(ctx.model_evaluation_accuracy || []).some((m) => m && m.split && /real-world/i.test(m.split))
              ? <><strong>Development-set accuracy (not independent):</strong> how often each model was right on the real-world development set named next to each number. That set influenced development, so it is not an independent test. It says nothing about this photo.</>
              : <>How often each model was right on a held-out <em>laboratory</em> test set. Says nothing about this photo.</>}
          </p>
          <ul>{(ctx.model_evaluation_accuracy || []).filter(Boolean).map((m) => <li key={m.model}>{m.model}: <strong>{pct(m.value, 2)}</strong> ({m.n_images.toLocaleString()} images{m.split && /real-world/i.test(m.split) ? `, ${m.split}` : ""})</li>)}</ul>
          {headlineMain && <p className="small">{headlineMain}</p>}
          {headlineSealed && (
            <div className="notions__historical" data-testid="historical-sealed-result">
              <h4>Historical result — grape only (3 of 36 classes). Not Plantify's overall accuracy.</h4>
              <p className="small">
                Measured once on 15 Nov 2026 on an earlier single-model version (ViT-B/16 alone, before the two-model fusion) with a sealed photograph set. That set could only evaluate Grape black rot, esca and healthy, and it is now used up.
                It says nothing about the other 33 classes, the other crops or the system you are using now. Original sentence: “{headlineSealed}”
              </p>
            </div>
          )}
          {ext && ext.available && !ext.headline && (
            <p className="small">On independent <em>real-world</em> photographs ({ext.n_supported_field_images.toLocaleString()}): <strong>{pct(ext.primary_model_accuracy.rate, 1)}</strong>
              {" "}(95% CI {pct(ext.primary_model_accuracy.ci95[0], 1)}–{pct(ext.primary_model_accuracy.ci95[1], 1)}). The 95% target was {ext.target_95_percent_reached ? "reached" : "not reached"}.</p>
          )}
        </div>
        <div>
          <h3>2 · Confidence for this photograph</h3>
          <p className="muted small">
            {typeof imageConfidence === "number"
              ? <>The <strong>fused</strong> score of the two models for the decided class on <em>this</em> photo (shown once, at the top of the page). It is not either single model's score, not accuracy and not severity.</>
              : <>Not available: no diagnosis was made, so there is no confidence to report.</>}
          </p>
        </div>
        <div>
          <h3>3 · Evidence verification</h3>
          <p className="muted small">Whether the models, similar reference photographs and the knowledge base support the prediction. A status, not a percentage.</p>
          <p className="small">See the "Evidence verification" panel.</p>
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------------------- feedback
export function FeedbackForm({ result, file, labels }) {
  const [label, setLabel] = useState("");
  const [note, setNote] = useState("");
  const [consent, setConsent] = useState(false);
  const [state, setState] = useState({ busy: false, done: null, error: null });
  const predicted = result.candidate && result.candidate.raw_label;
  if (!result.candidate) return null;
  const submit = async (e) => {
    e.preventDefault();
    setState({ busy: true, done: null, error: null });
    try {
      const d = await api.submitFeedback({ analysisId: result.analysis_id, claimedLabel: label, note, consent, file });
      setState({ busy: false, done: d, error: null });
    } catch (err) {
      setState({ busy: false, done: null, error: err });
    }
  };
  return (
    <details className="card feedback" data-testid="feedback-form">
      <summary><strong>This result looks wrong — report it</strong></summary>
      <p className="muted small">
        Your report is stored as <em>pending</em>. It is not treated as the correct answer, it does not change any model, and nothing is retrained automatically. A human reviewer
        must verify it before it could ever be used for a future, separately approved retraining.
      </p>
      {state.done ? (
        <Banner kind="info" title="Report received">{state.done.message}</Banner>
      ) : (
        <form onSubmit={submit} className="stack">
          <label>What do you believe the correct condition is?
            <select value={label} onChange={(e) => setLabel(e.target.value)} required aria-label="Correct condition">
              <option value="">Choose…</option>
              {labels.filter((l) => l !== predicted).map((l) => <option key={l} value={l}>{nice(l)}</option>)}
            </select>
          </label>
          <label>Note (optional)
            <textarea value={note} maxLength={500} onChange={(e) => setNote(e.target.value)} rows={2} />
          </label>
          <label className="check">
            <input type="checkbox" checked={consent} disabled={!file} onChange={(e) => setConsent(e.target.checked)} />
            <span>I agree that this photograph may be stored (without location or camera metadata) so a reviewer can check it{!file && " — the original file is not available after a page reload"}.</span>
          </label>
          <ErrorBanner error={state.error} />
          <button className="btn" type="submit" disabled={!label || state.busy}>{state.busy ? "Sending…" : "Send report"}</button>
        </form>
      )}
    </details>
  );
}

// ---------------------------------------------------------------------------------------------------------------- external field evaluation (Models page)
const rate = (o) => (o && typeof o.rate === "number" ? pct(o.rate, 1) : "n/a");
const ci = (o) => (o && o.ci95 ? ` (95% CI ${pct(o.ci95[0], 1)}–${pct(o.ci95[1], 1)})` : "");

// The figures of the CURRENTLY SERVED rule (fusion of ViT-B/16 + MobileNetV2 with centre-crop views and the five tiers). All of them are development-set figures.
export function CurrentEvaluation() {
  const [d, setD] = useState(null);
  useEffect(() => { api.currentEvaluation().then(setD).catch(() => setD({ available: false })); }, []);
  if (!d || !d.available || !d.fusion) return null;
  const m = d.fusion.measured_development, t = d.tiers && d.tiers.measured_development;
  const TIER = [["CONFIRMED", "Confirmed"], ["PROBABLE", "Probable"], ["UNCERTAIN", "Uncertain"], ["UNSUPPORTED", "Possibly unsupported"], ["UNSUITABLE", "Unsuitable image"]];
  return (
    <div className="card" data-testid="current-evaluation">
      <h2>Current system on real-world photographs <span className="badge badge--warn">development set — not independent</span></h2>
      <p className="muted small">Measured on {m.set}. This set influenced development (the fusion weights and thresholds were fitted on data from the same collections), so these figures are <strong>not</strong> an estimate of accuracy on new photographs.</p>
      <div className="table-wrap">
        <table className="table">
          <thead><tr><th>Measure</th><th>Value</th></tr></thead>
          <tbody>
            <tr><td>Fused ViT-B/16 + MobileNetV2 with centre-crop views: accuracy over all photographs</td><td>{pct(m.accuracy_fusion, 2)}</td></tr>
            <tr><td>ViT-B/16 alone (same set)</td><td>{pct(m.accuracy_vit_alone, 2)}</td></tr>
            <tr><td>Photographs Plantify confirms (coverage)</td><td>{pct(m.confirmed_coverage_with_gates, 1)}</td></tr>
            <tr><td>Accuracy among the confirmed photographs only (selective accuracy, not overall)</td><td>{pct(m.accuracy_among_confirmed_with_gates, 1)}</td></tr>
            <tr><td>Unsupported-crop photographs wrongly confirmed</td><td>{pct(m.false_confirmed_unsupported_crop_test, 2)}</td></tr>
          </tbody>
        </table>
      </div>
      {t && t.share && (
        <>
          <h3 style={{ marginTop: "1rem" }}>By result tier</h3>
          <div className="table-wrap">
            <table className="table">
              <thead><tr><th>Tier</th><th>Share of photographs</th><th>Correct within the tier</th></tr></thead>
              <tbody>{TIER.map(([k, label]) => <tr key={k}><td>{label}</td><td>{pct(t.share[k], 1)}</td><td>{pct(t.accuracy[k], 1)}</td></tr>)}</tbody>
            </table>
          </div>
        </>
      )}
      <p className="muted small">{d.note} Per-model accuracy on the same set: {Object.entries(d.model_accuracy || {}).filter(([k]) => !/cnn/.test(k)).map(([k, v]) => `${k.replace(/_rw_v3/, "")} ${pct(v.value, 1)}`).join(", ")}.
        "Correct within the tier" is the share of the tier's photographs whose fused prediction was the right class; for Uncertain, Possibly unsupported and Unsuitable image that prediction is <em>not</em> shown to the user as a diagnosis (docs/V7_ACCURACY_REPORT.md, section 5).</p>
    </div>
  );
}

export function ExternalEvaluation() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { api.externalEvaluation().then(setData).catch(setError); }, []);
  if (error) return <ErrorBanner error={error} />;
  if (!data) return <Spinner label="Loading the external field evaluation…" />;
  if (!data.available || !data.pooled_field_test) return <Banner kind="info" title="External field evaluation">{data.message || "No external field-image evaluation report is available."}</Banner>;
  const P = data.pooled_field_test, pv = data.pv_test, un = data.unrelated_test_half;
  const f1 = P.macro_precision_recall_f1;
  return (
    <div className="card" data-testid="external-evaluation">
      <h2>Independent real-world photographs <span className="badge badge--muted">earlier baseline</span></h2>
      <Banner kind="warn" title="This is an earlier baseline, not the system you are using now">
        Evaluated {String(data.created || "").slice(0, 10) || "on an earlier date"} for the {data.policy && data.policy.primary_model === "vit" ? "laboratory-trained ViT-B/16 before any real-world fine-tuning" : "model configuration of that date"}.
        The currently served models were later fine-tuned on real-world photographs, so these figures do not describe them; the current development figures are in
        "Current system on real-world photographs" above, and docs/V7_ACCURACY_REPORT.md also reports the two collections never seen in training.
      </Banner>
      <p className="muted">
        The accuracy of the laboratory test split is for laboratory photographs. This section measured that earlier system on <strong>real-world field photographs</strong> that were not used to
        train, tune or retrieve at the time (PlantDoc test, PlantWild, Plant Pathology 2021, DigiGreen). Development and test sets were separated by source and near-duplicates were removed.
      </p>
      <Banner kind={P.target_95_percent_reached ? "info" : "warn"} title={P.target_95_percent_reached ? "95% target reached" : "The 95% external-accuracy target was NOT reached"}>
        Measured accuracy of the primary model on {P.n_supported_labelled.toLocaleString()} supported real-world photographs: <strong>{rate(P.accuracy_overall_primary_model)}</strong>{ci(P.accuracy_overall_primary_model)}.
        The result is reported as measured; nothing was tuned on these test images to raise it.
      </Banner>
      <div className="table-wrap">
        <table className="table">
          <thead><tr><th>Measure</th><th>Value</th></tr></thead>
          <tbody>
            <tr><td>Overall accuracy (primary model, all supported photographs)</td><td>{rate(P.accuracy_overall_primary_model)}{ci(P.accuracy_overall_primary_model)}</td></tr>
            <tr><td>Macro precision / recall / F1</td><td>{pct(f1.precision, 1)} / {pct(f1.recall, 1)} / {pct(f1.f1, 1)} ({f1.n_classes} classes)</td></tr>
            <tr><td>Share of photographs Plantify confirms</td><td>{rate(P.confirmed_coverage)}{ci(P.confirmed_coverage)}</td></tr>
            <tr><td>Accuracy within the confirmed subset (selective accuracy, not overall)</td><td>{rate(P.accuracy_of_confirmed)}{ci(P.accuracy_of_confirmed)}</td></tr>
            <tr><td>False rejection rate (supported photographs rejected)</td><td>{rate(P.false_rejection_rate)}{ci(P.false_rejection_rate)}</td></tr>
            <tr><td>Not confirmed (uncertain + rejected)</td><td>{rate(P.not_confirmed_rate)}</td></tr>
            {P.false_acceptance_rate_unsupported_images && <tr><td>False acceptance (unsupported crops / non-plants confirmed)</td><td>{rate(P.false_acceptance_rate_unsupported_images)}{ci(P.false_acceptance_rate_unsupported_images)}</td></tr>}
            {un && <tr><td>False acceptance on unrelated images (animals, buildings, soil, …)</td><td>{un.false_acceptance_rate_unsupported_images.k} of {un.false_acceptance_rate_unsupported_images.n}</td></tr>}
            {P.provisional_agreement && <tr><td>When all 3 models and the references agree (provisional, not a confirmation)</td><td>correct {rate(P.provisional_agreement.precision)}{ci(P.provisional_agreement.precision)}, in {rate(P.provisional_agreement.coverage)} of photographs</td></tr>}
            {pv && <tr><td>Laboratory held-out test split (for contrast)</td><td>{rate(pv.accuracy_overall_primary_model)} accuracy; {rate(pv.confirmed_subset && pv.confirmed_subset.coverage)} confirmed</td></tr>}
          </tbody>
        </table>
      </div>
      <h3>Per dataset</h3>
      <div className="table-wrap">
        <table className="table">
          <thead><tr><th>Dataset</th><th>Supported photos</th><th>Accuracy (primary)</th><th>Crop-level accuracy</th><th>Confirmed</th></tr></thead>
          <tbody>
            {Object.entries(data.datasets).map(([k, d]) => (
              <tr key={k}><td>{k}</td><td>{d.n_supported_labelled.toLocaleString()}</td>
                <td>{d.n_supported_labelled ? rate(d.accuracy_overall_primary_model) : "n/a (no supported labels)"}</td>
                <td>{d.n_supported_labelled ? rate(d.crop_level_accuracy_primary_model) : "n/a"}</td>
                <td>{rate(d.status_distribution_all_images && d.status_distribution_all_images.CONFIRMED)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">The full per-class table and confusion matrix are available from <code>GET /api/model/external-evaluation?detail=1</code> and in docs/FIELD_EVALUATION.md.</p>
    </div>
  );
}
