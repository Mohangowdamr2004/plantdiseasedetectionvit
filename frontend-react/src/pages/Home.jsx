import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client.js";
import { ErrorBanner, Spinner, formatDate, pct } from "../components/widgets.jsx";
import { useAuth } from "../auth/AuthContext.jsx";
import Dashboard from "./Dashboard.jsx";

// Dashboard. Every number on this page is read from the running backend (named in its caption); nothing is estimated or invented, and nothing here is "live monitoring":
// Plantify analyses photographs that the user uploads, and the dashboard only reports the state of this server and this browser's own saved analyses.
const slug = (s) => String(s || "").toLowerCase().replace(/[^a-z]+/g, "");
const uptime = (s) => (typeof s !== "number" ? "n/a" : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);

function Kpi({ label, value, def }) {
  return (
    <div className="kpi">
      <p className="kpi__label">{label}</p>
      <p className="kpi__value">{value}</p>
      <p className="kpi__def">{def}</p>
    </div>
  );
}

// Anonymous mode (no account): this browser's own saved analyses, exactly as before accounts existed. Signed-in users get <Dashboard/> instead.
function GuestHome() {
  const [models, setModels] = useState(null);
  const [error, setError] = useState(null);
  const [health, setHealth] = useState(null);
  const [history, setHistory] = useState(null);
  const [coverage, setCoverage] = useState(null);
  const [refs, setRefs] = useState(null);

  const load = useCallback(() => {
    setError(null);
    api.models().then((d) => setModels(d.models)).catch(setError);
    // secondary sources: a failure of any of them only hides its own panel (the backend-unavailable banner above already says what is wrong)
    api.health().then(setHealth).catch(() => {});
    api.history(5).then(setHistory).catch(() => setHistory({ items: [], total: 0, failed: true }));
    api.coverage().then(setCoverage).catch(() => {});
    api.healthyReferences().then(setRefs).catch(() => {});
  }, []);
  useEffect(load, [load]);

  const crops = coverage && Array.isArray(coverage.crops) ? coverage.crops : null;
  const recent = history && Array.isArray(history.items) ? history.items : null;
  const refFor = (cropName) => {
    const list = refs && Array.isArray(refs.crops) ? refs.crops : [];
    const key = slug(cropName).slice(0, 5);
    return list.find((r) => slug(r.crop_key).startsWith(key));
  };

  return (
    <div className="container">
      <section className="welcome" aria-labelledby="welcome-title">
        <div>
          <p className="eyebrow" style={{ color: "#a8e0bb" }}>Plant disease detection</p>
          <h1 id="welcome-title">Spot plant disease early. Know what to do next.</h1>
          <p>Upload a leaf photograph. Two independently trained models (ViT-B/16 and MobileNetV2) analyse it, and Plantify tells you when it is <em>not</em> sure instead of guessing.</p>
        </div>
        <div className="welcome__actions">
          <Link className="btn btn--light btn--lg" to="/detect">Detect a disease</Link>
          <Link className="btn btn--outline btn--lg" to="/assistant">Ask the assistant</Link>
        </div>
      </section>

      <div style={{ marginTop: "1rem" }}><ErrorBanner error={error} onRetry={load} /></div>

      {(crops || (recent && !history.failed)) && (
        <div className="kpis" aria-label="Key figures">
          {crops && <Kpi label="Crops covered" value={coverage.n_crops} def="Crops with a documented healthy class and conditions (knowledge base)." />}
          {crops && <Kpi label="Classes" value={coverage.n_classes} def="Crop / condition classes the models can name, including healthy." />}
          {recent && !history.failed && <Kpi label="Saved analyses" value={history.total ?? recent.length} def="Confirmed results saved for this browser. Photographs are never stored." />}
        </div>
      )}

      <div className="dash-cols">
        <section className="card" aria-labelledby="recent-title">
          <div className="row"><h2 id="recent-title">Recent activity</h2><Link className="small" to="/history">View all</Link></div>
          {!history && !error && <Spinner label="Loading recent activity…" />}
          {history && history.failed && <p className="muted">Recent activity could not be loaded.</p>}
          {recent && recent.length === 0 && !history.failed && <p className="muted">No saved analyses yet. A result is saved only when Plantify confirms it. <Link to="/detect">Analyse a leaf</Link>.</p>}
          {recent && recent.length > 0 && (
            <ul className="activity">
              {recent.map((h) => (
                <li key={h.id}>
                  <span><strong>{h.disease}</strong><span className="activity__meta">{h.plant} · {formatDate(h.created_at)}</span></span>
                  <span className="badge badge--ok">{pct(h.confidence, 1)}</span>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="card" aria-labelledby="status-title">
          <h2 id="status-title">System status</h2>
          {!models && !error && <Spinner label="Checking models…" />}
          <ul className="status-list">
            {health && health.status && <li><span><span className="dot" aria-hidden="true" />Backend</span><span>{health.status} · {health.device} · up {uptime(health.uptime_seconds)}</span></li>}
            {models && models.map((m) => (
              <li key={m.key}>
                <span>{m.label}{m.workflow_role === "primary" ? " (primary)" : m.workflow_role === "secondary" ? " (secondary)" : ""}</span>
                <span className={`badge ${m.available ? "badge--ok" : "badge--muted"}`}>{m.available ? "ready" : "not trained yet"}</span>
              </li>
            ))}
            {health && health.knowledge_base_documents != null && <li><span>Knowledge base</span><span>{health.knowledge_base_documents} documents</span></li>}
            {health && health.image_aware_analysis && health.image_aware_analysis.vector_database && <li><span>Vector database</span><span>{health.image_aware_analysis.vector_database}</span></li>}
          </ul>
          {models && models.some((m) => m.available) && <p className="muted small">Models load into memory on first use, so the first analysis after start-up is slower.</p>}
          {models && models.map((m) => !m.available && m.unavailable_reason ? <p className="muted small" key={m.key}>{m.label}: {m.unavailable_reason}</p> : null)}
        </section>
      </div>

      {crops && (
        <section className="card" aria-labelledby="coverage-title">
          <h2 id="coverage-title">Crop coverage</h2>
          <p className="muted small">Plantify can only name the conditions listed for these crops; a photograph of any other plant cannot be diagnosed. Source: {coverage.source}.</p>
          <div className="crop-grid">
            {crops.map((c) => {
              const r = refFor(c.crop);
              const n = c.conditions.length + (c.has_healthy_class ? 1 : 0);
              return (
                <div className="crop-tile" key={c.crop}>
                  {r ? <img src={api.assetUrl(r.image_url)} alt={`Healthy ${c.crop} leaf (reference photograph)`} loading="lazy" width="140" height="76" /> : <div style={{ height: 76, background: "var(--sand)", padding: 0 }} aria-hidden="true" />}
                  <div><strong>{c.crop}</strong><span>{n} {n === 1 ? "class" : "classes"}</span></div>
                </div>
              );
            })}
          </div>
          <details className="cond">
            <summary>Conditions per crop</summary>
            <ul>{crops.map((c) => <li key={c.crop}><strong>{c.crop}</strong>: {c.conditions.length ? c.conditions.join(", ") : "healthy class only"}{c.has_healthy_class && c.conditions.length ? ", healthy" : ""}</li>)}</ul>
          </details>
        </section>
      )}
    </div>
  );
}

export default function Home() {
  const { user } = useAuth();
  return user ? <Dashboard /> : <GuestHome />;
}
