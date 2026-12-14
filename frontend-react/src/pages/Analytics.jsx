import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client.js";
import { Donut, Histogram, OUTCOME_META, StackedBars, TimeSeries } from "../components/InsightCharts.jsx";
import Icon from "../components/Icon.jsx";
import { TierBadge, fmtPct, when } from "../components/tier.jsx";
import { EmptyState, ErrorBanner, Spinner } from "../components/widgets.jsx";

const iso = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const daysAgo = (n) => { const d = new Date(); d.setDate(d.getDate() - n); return d; };
const PRESETS = [["7", "7 days", 6], ["30", "30 days", 29], ["90", "90 days", 89], ["365", "12 months", 364], ["all", "All time", 3659]];

function Kpi({ label, value, def }) {
  return <div className="kpi"><p className="kpi__label">{label}</p><p className="kpi__value">{value}</p><p className="kpi__def">{def}</p></div>;
}

// "My analytics": every chart is an aggregate over THIS account's saved detections for the chosen dates (GET /api/me/analytics). Nothing is sampled or filled in:
// a range without detections shows an empty state, not a chart.
export default function Analytics() {
  const [preset, setPreset] = useState("30");
  const [from, setFrom] = useState(iso(daysAgo(29)));
  const [to, setTo] = useState(iso(new Date()));
  const [mode, setMode] = useState("count");
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [applied, setApplied] = useState({ from: iso(daysAgo(29)), to: iso(new Date()) });

  const load = useCallback(() => {
    setError(null);
    setBusy(true);
    api.me.analytics({ from: applied.from, to: applied.to, tz: new Date().getTimezoneOffset() }).then(setData).catch(setError).finally(() => setBusy(false));
  }, [applied]);
  useEffect(load, [load]);

  const choose = (key, days) => { setPreset(key); const f = iso(daysAgo(days)), t = iso(new Date()); setFrom(f); setTo(t); setApplied({ from: f, to: t }); };
  const customInvalid = !from || !to || from > to;
  const applyCustom = (e) => { e.preventDefault(); if (customInvalid) return; setPreset("custom"); setApplied({ from, to }); };

  const segments = useMemo(() => (data ? OUTCOME_META.map(([k, label, color]) => ({ key: k, label, color, value: data.outcomes[k] })) : []), [data]);
  const cropRows = useMemo(() => (data ? data.crops.map((c) => ({ key: c.crop, label: c.crop, confirmed: c.confirmed, unconfirmed: c.unconfirmed, total: c.total })) : []), [data]);
  const diseaseRows = useMemo(() => (data ? data.diseases.map((d) => ({ key: d.raw_label, label: `${d.crop} — ${d.disease}`, confirmed: d.confirmed, unconfirmed: d.unconfirmed, total: d.total })) : []), [data]);
  const conf = data && data.confidence;

  return (
    <section className="container analytics">
      <div className="page-head">
        <div className="row"><h1>My analytics</h1><Link className="btn btn--ghost" to="/history"><Icon name="history" size={18} />Detection history</Link></div>
        <p className="muted">Charts built from your own saved detections. Healthy and disease counts include confirmed results only; probable, uncertain and single-model results are shown separately as “not confirmed”.</p>
      </div>

      <div className="card analytics__range" role="group" aria-label="Date range">
        <div className="seg" role="group" aria-label="Quick ranges">
          {PRESETS.map(([k, label, d]) => <button key={k} type="button" className={preset === k ? "is-active" : ""} aria-pressed={preset === k} onClick={() => choose(k, d)}>{label}</button>)}
        </div>
        <form className="analytics__custom" onSubmit={applyCustom}>
          <label className="field"><span>From</span><input type="date" value={from} max={to || undefined} onChange={(e) => setFrom(e.target.value)} aria-label="From date" /></label>
          <label className="field"><span>To</span><input type="date" value={to} min={from || undefined} max={iso(new Date())} onChange={(e) => setTo(e.target.value)} aria-label="To date" /></label>
          <button className="btn btn--ghost" type="submit" disabled={customInvalid}>Apply dates</button>
        </form>
        {customInvalid && from && to && <p className="small" role="alert" style={{ color: "var(--err)" }}>The start date must not be after the end date.</p>}
      </div>

      <ErrorBanner error={error} onRetry={load} />
      {!data && !error && <Spinner label="Loading your analytics…" />}

      {data && data.total === 0 && (
        <EmptyState title={data.all_time_total > 0 ? "No detections in this date range" : "No detections to chart yet"} action={{ to: "/detect", label: "Analyse a leaf" }}>
          {data.all_time_total > 0 ? `You have ${data.all_time_total} saved ${data.all_time_total === 1 ? "detection" : "detections"} in total. Choose a wider range to see them.`
            : "Every photograph you analyse while signed in is saved with its result, and these charts are drawn from those records. Nothing is shown until you have some."}
        </EmptyState>
      )}

      {data && data.total > 0 && (
        <div className={busy ? "is-busy" : undefined}>
          <div className="kpis" aria-label="Summary for the chosen dates">
            <Kpi label="Detections" value={data.total} def={`${data.range.from} to ${data.range.to}`} />
            <Kpi label="Confirmed healthy" value={data.outcomes.healthy} def="Confirmed results that found no disease." />
            <Kpi label="Confirmed disease" value={data.outcomes.disease} def="Confirmed results that named a disease." />
            <Kpi label="Average confidence" value={conf.mean == null ? "—" : fmtPct(conf.mean, 0)} def="Mean of the system's scores (not accuracy)." />
          </div>
          {data.total < 5 && <p className="muted small" role="note" style={{ marginTop: ".8rem" }}>Only {data.total} {data.total === 1 ? "detection" : "detections"} in this range, so trends are not meaningful yet. The charts show exactly these records.</p>}

          <div className="dash-cols dash-cols--even">
            <section className="card" aria-labelledby="an-time">
              <div className="row">
                <h2 id="an-time">Detections over time</h2>
                <div className="seg seg--sm" role="group" aria-label="Chart type">
                  <button type="button" className={mode === "count" ? "is-active" : ""} aria-pressed={mode === "count"} onClick={() => setMode("count")}>Per {data.timeline.granularity}</button>
                  <button type="button" className={mode === "cumulative" ? "is-active" : ""} aria-pressed={mode === "cumulative"} onClick={() => setMode("cumulative")}>Running total</button>
                </div>
              </div>
              <TimeSeries points={data.timeline.points} granularity={data.timeline.granularity} mode={mode} />
            </section>
            <section className="card" aria-labelledby="an-out">
              <h2 id="an-out">Healthy vs disease</h2>
              <Donut segments={segments} />
              <p className="muted small">“Not confirmed” results (probable, uncertain, unsupported, single-model) are a model’s best guess and are never counted as healthy or diseased. “Unsuitable” photographs were rejected before any diagnosis.</p>
            </section>
          </div>

          <div className="dash-cols dash-cols--even">
            <section className="card" aria-labelledby="an-crops">
              <h2 id="an-crops">Detections by crop</h2>
              <StackedBars rows={cropRows} empty="No result in this range named a crop." />
            </section>
            <section className="card" aria-labelledby="an-dis">
              <h2 id="an-dis">Detections by disease</h2>
              <StackedBars rows={diseaseRows} empty="No result in this range named a disease." />
            </section>
          </div>

          <section className="card" aria-labelledby="an-conf">
            <h2 id="an-conf">Confidence distribution</h2>
            {conf.n === 0 ? <p className="muted">None of the detections in this range carries a confidence score.</p> : (
              <>
                <Histogram bins={conf.bins} />
                <p className="muted small">{conf.n} scored {conf.n === 1 ? "result" : "results"} · median {fmtPct(conf.median, 1)} · lowest {fmtPct(conf.min, 1)} · highest {fmtPct(conf.max, 1)}. {conf.meaning}.</p>
              </>
            )}
          </section>

          <section className="card" aria-labelledby="an-list">
            <h2 id="an-list">Individual detections</h2>
            <p className="muted small">Each detection has its own report with its own confidence chart. {data.recent.length < data.total ? `Showing the latest ${data.recent.length} of ${data.total}; the full list is in your history.` : ""}</p>
            <div className="table-wrap">
              <table className="table table--stack" data-testid="detection-list">
                <thead><tr><th>Date</th><th>Crop</th><th>Result</th><th>Outcome</th><th>Confidence</th><th><span className="sr-only">Report</span></th></tr></thead>
                <tbody>
                  {data.recent.map((r) => (
                    <tr key={r.id}>
                      <td data-label="Date">{when(r.created_at)}</td>
                      <td data-label="Crop">{r.crop || "—"}</td>
                      <td data-label="Result"><Link to={`/history/${r.id}`}><strong>{r.crop ? (r.is_healthy ? "Healthy" : r.disease) : "No diagnosis"}</strong></Link></td>
                      <td data-label="Outcome"><TierBadge tier={r.tier} /></td>
                      <td data-label="Confidence">{fmtPct(r.fused_confidence, 1)}</td>
                      <td data-label="Report"><Link className="btn btn--ghost btn--sm" to={`/history/${r.id}`}>Open report</Link></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
          <p className="muted small">{data.source}. Dates use your browser’s time zone.</p>
        </div>
      )}
    </section>
  );
}
