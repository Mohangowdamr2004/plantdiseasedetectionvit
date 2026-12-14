import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client.js";
import { EmptyState, ErrorBanner, Spinner, formatDate, pct } from "../components/widgets.jsx";
import { useAuth } from "../auth/AuthContext.jsx";
import { MyHistory } from "./MyHistory.jsx";

// History rows come from the server (SQLite, partitioned by this browser's anonymous id). Two kinds exist and are labelled as such:
//   "analysis:*"  an evidence-checked analysis; the backend saves one ONLY when the result is Confirmed
//   anything else a single-model prediction (no confirmation step exists for it)
// Photographs and full results are not stored, so a past result cannot be re-opened; the row offers the one action that works from a label alone.
function statusOf(h) {
  if (String(h.model_key).startsWith("analysis:")) return { label: "Confirmed", kind: "ok" };
  return h.low_confidence ? { label: "Low confidence", kind: "warn" } : { label: "Single-model prediction", kind: "muted" };
}

// Anonymous mode (no account): this browser's own partition, as before accounts existed. Signed-in users get <MyHistory/> instead.
function GuestHistory() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [models, setModels] = useState({});
  useEffect(() => { api.models(true).then((d) => setModels(Object.fromEntries(d.models.map((m) => [m.key, m])))).catch(() => {}); }, []);
  const load = useCallback(() => {
    setError(null);
    api.history().then(setData).catch(setError);
  }, []);
  useEffect(load, [load]);

  const clear = async () => {
    if (!window.confirm("Delete all prediction history stored for this browser?")) return;
    try {
      await api.clearHistory();
      load();
    } catch (err) {
      setError(err);
    }
  };
  const modelLabel = (key) => (String(key).startsWith("analysis:") ? "Evidence-checked analysis" : models[key] ? models[key].label : key);

  return (
    <section className="container">
      <div className="page-head">
        <div className="row">
          <h1>Prediction history</h1>
          {data && data.items.length > 0 && <button className="btn btn--ghost" onClick={clear}>Clear history</button>}
        </div>
        <p className="muted">History is stored on the server against an anonymous id kept in this browser. Photos are never saved — only the predicted labels — so a past result cannot be re-opened; use “Ask the assistant” to read about it.</p>
      </div>
      <ErrorBanner error={error} onRetry={load} />
      {!data && !error && <Spinner label="Loading history…" />}
      {data && data.items.length === 0 && (
        <EmptyState title="No predictions yet" action={{ to: "/detect", label: "Analyse a leaf" }}>
          Your detections will be listed here. An evidence-checked analysis is saved only when Plantify confirms the result.
        </EmptyState>
      )}
      {data && data.items.length > 0 && (
        <div className="card table-wrap">
          <table className="table table--stack">
            <thead><tr><th>Crop</th><th>Predicted condition</th><th>Date</th><th>Status</th><th>Confidence</th><th>Model</th><th>Action</th></tr></thead>
            <tbody>
              {data.items.map((h) => {
                const st = statusOf(h);
                return (
                  <tr key={h.id}>
                    <td data-label="Crop">{h.plant}</td>
                    <td data-label="Condition"><strong>{h.disease}</strong>{h.filename ? <small>{h.filename}</small> : null}</td>
                    <td data-label="Date">{formatDate(h.created_at)}</td>
                    <td data-label="Status"><span className={`badge badge--${st.kind === "ok" ? "ok" : st.kind === "warn" ? "warn" : "muted"}`} style={{ marginLeft: 0 }}>{st.label}</span></td>
                    <td data-label="Confidence" title="The model's score for the saved class on that photograph; not accuracy and not severity">{pct(h.confidence, 1)}</td>
                    <td data-label="Model">{modelLabel(h.model_key)}
                      {models[h.model_key] && models[h.model_key].role === "reference" && <span className="badge badge--muted">reference</span>}</td>
                    <td data-label="Action"><Link to="/assistant" state={{ contextLabel: h.raw_label, contextName: `${h.plant} — ${h.disease}` }}>Ask the assistant</Link></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="muted small">{data.total} stored prediction(s).</p>
        </div>
      )}
    </section>
  );
}

export default function History() {
  const { user } = useAuth();
  return user ? <MyHistory /> : <GuestHistory />;
}
