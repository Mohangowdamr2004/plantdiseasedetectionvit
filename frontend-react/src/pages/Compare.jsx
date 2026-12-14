import { useCallback, useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api/client.js";
import { Banner, ErrorBanner, Spinner, pct } from "../components/widgets.jsx";
import { CurrentEvaluation, ExternalEvaluation } from "../components/AnalysisPanels.jsx";
import ConfusionExplorer from "../components/ConfusionExplorer.jsx";

const mins = (s) => (typeof s === "number" ? `${(s / 60).toFixed(1)} min` : "n/a");
const num = (v, d = 1) => (typeof v === "number" ? v.toFixed(d) : "n/a");
const axis = { tick: { style: { fill: "var(--muted)", fontSize: 12 } }, axisLine: { stroke: "var(--line)" }, tickLine: false };

// Three kinds of evidence are kept in three separate sections, each with its own label, and are never drawn in one chart:
//   1  the CURRENT system on real-world photographs (development set: not independent)
//   2  LABORATORY test split (single leaves on plain backgrounds)
//   3  an EARLIER independent real-world baseline
function Section({ id, n, kind, title, children }) {
  return (
    <section className={`evidence evidence--${kind}`} id={id} aria-labelledby={`${id}-h`}>
      <header className="evidence__head"><span className="evidence__n" aria-hidden="true">{n}</span><h2 id={`${id}-h`}>{title}</h2></header>
      {children}
    </section>
  );
}

export default function Compare() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [showArchived, setShowArchived] = useState(false);
  const load = useCallback(() => {
    setError(null);
    api.performance().then(setData).catch(setError);
  }, []);
  useEffect(load, [load]);

  if (error) return <section className="container"><ErrorBanner error={error} onRetry={load} /></section>;
  if (!data) return <section className="container"><Spinner label="Loading evaluation report…" /></section>;

  const allRows = data.models || [];
  const rows = allRows.filter((r) => showArchived || r.key !== "cnn");   // the Custom CNN is archived (kept in the report, hidden by default in the tables and bar charts)
  const metricData = rows.map((r) => ({
    name: r.label, Accuracy: +(r.accuracy * 100).toFixed(2), "Macro F1": +(r.macro_f1 * 100).toFixed(2),
    "Weighted F1": +(r.weighted_f1 * 100).toFixed(2),
  }));
  const costData = rows.map((r) => ({
    name: r.label, "Size (MB)": +num(r.model_size_mb), "CPU latency (ms)": +num(r.latency_cpu_ms),
  }));
  const minMetric = metricData.length ? Math.max(0, Math.floor(Math.min(...metricData.flatMap((d) => [d.Accuracy, d["Macro F1"], d["Weighted F1"]])) - 5)) : 0;

  return (
    <section className="container">
      <div className="page-head">
        <h1>Model comparison</h1>
        <p className="muted">Three kinds of evidence, kept apart: the current system on real-world photographs (development set), the laboratory test split, and an earlier real-world baseline. Nothing is estimated or copied from training logs.</p>
      </div>
      <nav className="evidence-nav" aria-label="Evidence sections">
        <a href="#ev-current"><span>1</span>Current system, real-world photographs</a>
        <a href="#ev-lab"><span>2</span>Laboratory test split</a>
        <a href="#ev-baseline"><span>3</span>Earlier external baseline</a>
      </nav>

      <Section id="ev-current" n="1" kind="current" title="Current system on real-world photographs">
        <CurrentEvaluation />
      </Section>

      <Section id="ev-lab" n="2" kind="lab" title="Laboratory test split">
        <Banner kind="info" title="Laboratory test split (below): what these numbers do and do not show">
          The metrics, tables and confusion matrices below are on the held-out test split ({data.test_split || "ml/data/manifest.csv, split=test"}) of the PlantVillage-style dataset: single leaves on a plain
          background. They do not measure accuracy on field photographs (cluttered backgrounds, other cameras and lighting), and they are not the accuracy of the current system. Differences
          of a few tenths of a percentage point between models correspond to a handful of images.
        </Banner>

        <label className="check">
          <input type="checkbox" checked={showArchived} onChange={(e) => setShowArchived(e.target.checked)} />
          <span>Also show the archived Custom CNN<small className="muted"> — preserved and evaluated, but not part of the main two-model workflow.</small></span>
        </label>

        {!data.available && (
          <Banner kind="info" title="No evaluated models yet">{data.message || "No model has been evaluated on the test split yet."}</Banner>
        )}

        {rows.length > 0 && (
          <>
            <div className="card">
              <h3 className="card__title">Laboratory test-split metrics (%)</h3>
              <p className="muted small">The vertical axis starts at {minMetric}%, not 0, so small differences look larger than they are.</p>
              <div className="chart">
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={metricData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" vertical={false} />
                    <XAxis dataKey="name" {...axis} /><YAxis domain={[minMetric, 100]} {...axis} /><Tooltip /><Legend />
                    <Bar dataKey="Accuracy" fill="#1f6b49" radius={[4, 4, 0, 0]} /><Bar dataKey="Macro F1" fill="#4aa874" radius={[4, 4, 0, 0]} /><Bar dataKey="Weighted F1" fill="#a9d9bc" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <h3 className="card__title">Confusion matrix</h3>
              <p className="muted small">Pick a model to see where it mixes diseases up on the laboratory test split. One matrix at a time, large enough to read.</p>
              <ConfusionExplorer models={allRows} />
            </div>

            <div className="card">
              <h3 className="card__title">Details</h3>
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr><th>Model</th><th>Accuracy</th><th>Macro P</th><th>Macro R</th><th>Macro F1</th><th>Weighted F1</th>
                      <th>Params</th><th>Size</th><th>CPU ms</th><th>GPU ms</th><th>Training</th><th>Epochs</th><th>Train imgs</th></tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.key}>
                        <td><strong>{r.label}</strong></td>
                        <td>{pct(r.accuracy)}</td><td>{pct(r.macro_precision)}</td><td>{pct(r.macro_recall)}</td>
                        <td>{pct(r.macro_f1)}</td><td>{pct(r.weighted_f1)}</td>
                        <td>{(r.parameters / 1e6).toFixed(2)} M</td><td>{num(r.model_size_mb)} MB</td>
                        <td>{num(r.latency_cpu_ms)}</td><td>{num(r.latency_gpu_ms)}</td><td>{mins(r.training_seconds)}</td>
                        <td>{r.epochs_completed ?? "n/a"}{r.epochs_planned ? ` / ${r.epochs_planned}` : ""}</td>
                        <td>{r.train_images ?? "n/a"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {rows.map((r) => r.provenance && (
                <p key={r.key} className="muted small"><strong>{r.label}:</strong> {r.provenance}{r.stop_reason ? ` — ${r.stop_reason}` : ""}</p>
              ))}
            </div>

            <div className="card">
              <h3 className="card__title">Size and CPU latency</h3>
              <div className="chart">
                <ResponsiveContainer width="100%" height={260}>
                  <BarChart data={costData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" vertical={false} />
                    <XAxis dataKey="name" {...axis} /><YAxis {...axis} /><Tooltip /><Legend />
                    <Bar dataKey="Size (MB)" fill="#1f6b49" radius={[4, 4, 0, 0]} /><Bar dataKey="CPU latency (ms)" fill="#8ccaa5" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </>
        )}

        {data.references && data.references.length > 0 && (
          <div className="card">
            <h3 className="card__title">Reference models (not trained in this project)</h3>
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Model</th><th>Accuracy on the same test split</th><th>Macro F1</th><th>Provenance</th></tr></thead>
                <tbody>{data.references.map((r) => (
                  <tr key={r.key}><td>{r.label}</td><td>{pct(r.accuracy)}</td><td>{pct(r.macro_f1)}</td><td className="wrap">{r.provenance}</td></tr>
                ))}</tbody>
              </table>
            </div>
          </div>
        )}

        {data.unavailable && data.unavailable.length > 0 && (
          <div className="card">
            <h3 className="card__title">Not available</h3>
            <ul>{data.unavailable.map((u) => <li key={u.key}><strong>{u.label}</strong>: {u.reason}</li>)}</ul>
          </div>
        )}
      </Section>

      <Section id="ev-baseline" n="3" kind="baseline" title="Earlier external baseline">
        <ExternalEvaluation />
      </Section>
    </section>
  );
}
