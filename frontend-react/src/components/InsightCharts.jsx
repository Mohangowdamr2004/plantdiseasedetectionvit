import { useState } from "react";

// Charts of the V7 insights. Dependency-free SVG / CSS like the dashboard charts: one fixed 0-100 % scale for probabilities (bars are never rescaled to look bigger), a legend whenever two
// series are shown, every value readable as text (labels beside the marks and a "values as a table" view), colours always paired with words. Nothing is drawn from invented numbers:
// every chart receives the real values and returns nothing when it has none.

export const OUTCOME_META = [
  ["healthy", "Healthy (confirmed)", "var(--c-healthy)"],
  ["disease", "Disease (confirmed)", "var(--c-disease)"],
  ["not_confirmed", "Not confirmed", "var(--c-unconf)"],
  ["unsuitable", "Unsuitable photo", "var(--c-unsuit)"],
];
const pctText = (v, d = 1) => `${(v * 100).toFixed(d)}%`;
const fmtDate = (iso, gran) => {
  const d = new Date(`${iso}T12:00:00`);
  return gran === "month" ? d.toLocaleDateString(undefined, { month: "short", year: "numeric" }) : d.toLocaleDateString(undefined, { day: "numeric", month: "short" });
};

function Legend({ items }) {
  return <ul className="legend" aria-label="Legend">{items.map(([k, label, color]) => <li key={k}><span className="legend__swatch" style={{ background: color }} aria-hidden="true" />{label}</li>)}</ul>;
}

// ------------------------------------------------------------------------------------------------ probability bars (one detection)
export function ProbabilityChart({ title, items, other = null, otherLabel = "All other classes", caption, topIsDecision = true, testId }) {
  if (!items || items.length === 0) return null;
  const rows = [...items.map((i, idx) => ({ ...i, top: topIsDecision && idx === 0 })), ...(typeof other === "number" && other >= 0.0005 ? [{ label: otherLabel, probability: other, other: true }] : [])];
  return (
    <figure className="probchart" data-testid={testId || "probability-chart"} aria-label={title}>
      {title && <figcaption className="probchart__title">{title}</figcaption>}
      <ul className="probchart__rows" role="list">
        {rows.map((r, i) => (
          <li key={`${r.label}-${i}`} className={r.top ? "is-top" : r.other ? "is-other" : ""} aria-label={`${r.label}: ${pctText(r.probability)}`}>
            <span className="probchart__label">{r.label}{r.top && <span className="badge badge--ok" style={{ marginLeft: ".4rem" }}>decided</span>}</span>
            <span className="probchart__track" aria-hidden="true"><span className="probchart__fill" style={{ width: `${Math.max(0.6, Math.min(100, r.probability * 100))}%` }} /></span>
            <span className="probchart__value">{pctText(r.probability)}</span>
          </li>
        ))}
      </ul>
      {caption && <p className="muted small probchart__caption">{caption}</p>}
      <details className="probchart__table">
        <summary>Show these values as a table</summary>
        <table className="table"><thead><tr><th>Candidate</th><th>Probability</th></tr></thead><tbody>{rows.map((r, i) => <tr key={i}><td>{r.label}</td><td>{pctText(r.probability, 2)}</td></tr>)}</tbody></table>
      </details>
    </figure>
  );
}

// ------------------------------------------------------------------------------------------------ time series (counts per period, or the running total)
export function TimeSeries({ points, granularity = "day", mode = "count", label = "Detections" }) {
  const [hover, setHover] = useState(null);
  if (!points || points.length === 0) return null;
  const key = mode === "cumulative" ? "cumulative" : "count";
  const max = Math.max(1, ...points.map((p) => p[key]));
  const W = 640, H = 190, pad = { l: 30, r: 8, t: 12, b: 24 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b, n = points.length, bw = iw / n;
  const ticks = max <= 4 ? Array.from({ length: max + 1 }, (_, i) => i) : [0, Math.round(max / 2), max];
  const X = (i) => pad.l + i * bw + bw / 2, Y = (v) => pad.t + ih - (v / max) * ih;
  const total = points.reduce((a, p) => a + p.count, 0);
  const line = points.map((p, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(p[key]).toFixed(1)}`).join(" ");
  const area = `${line} L${X(n - 1).toFixed(1)} ${pad.t + ih} L${X(0).toFixed(1)} ${pad.t + ih} Z`;
  const unit = granularity === "day" ? "day" : granularity === "week" ? "week" : "month";
  return (
    <figure className="chartfig timeseries" data-testid="timeseries">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${label} ${mode === "cumulative" ? "running total" : `per ${unit}`}: ${total} in ${n} ${unit}s`} onMouseLeave={() => setHover(null)}>
        {ticks.map((t) => <g key={t}><line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} className="chartfig__grid" /><text x={pad.l - 6} y={Y(t) + 3} textAnchor="end" className="chartfig__tick">{t}</text></g>)}
        {mode === "cumulative" ? (
          <><path d={area} className="timeseries__area" /><path d={line} className="timeseries__line" fill="none" />
            {n <= 60 && points.map((p, i) => <circle key={p.date} cx={X(i)} cy={Y(p[key])} r={hover === i ? 4.5 : 2.6} className="timeseries__dot" />)}</>
        ) : points.map((p, i) => p.count > 0 && <rect key={p.date} x={pad.l + i * bw + bw * 0.16} y={Y(p.count)} width={Math.max(2, bw * 0.68)} height={pad.t + ih - Y(p.count)} rx={Math.min(3, bw * 0.34)} className={hover === i ? "chartfig__bar is-hover" : "chartfig__bar"} />)}
        {[0, Math.floor((n - 1) / 2), n - 1].filter((v, i, a) => a.indexOf(v) === i).map((i) => <text key={i} x={X(i)} y={H - 6} textAnchor={i === 0 ? "start" : i === n - 1 ? "end" : "middle"} className="chartfig__tick">{fmtDate(points[i].date, granularity)}</text>)}
        {points.map((p, i) => <rect key={`h${p.date}`} x={pad.l + i * bw} y={pad.t} width={bw} height={ih} fill="transparent" tabIndex={n <= 62 ? 0 : undefined} aria-label={`${fmtDate(p.date, granularity)}: ${p.count} detection${p.count === 1 ? "" : "s"}, ${p.cumulative} in total`}
          onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} onBlur={() => setHover(null)} />)}
        {hover != null && (() => { const p = points[hover], tx = Math.min(W - 150, Math.max(pad.l, X(hover) - 70)); return <g pointerEvents="none"><rect x={tx} y={0} width={140} height={22} rx={6} className="chartfig__tip" /><text x={tx + 70} y={14} textAnchor="middle" className="chartfig__tiptext">{fmtDate(p.date, granularity)} · {mode === "cumulative" ? `${p.cumulative} total` : p.count}</text></g>; })()}
      </svg>
      <figcaption className="muted small">{mode === "cumulative" ? "Running total of detections" : `Detections per ${unit}`}{granularity === "week" ? " (weeks start on Monday)" : ""}.</figcaption>
    </figure>
  );
}

// ------------------------------------------------------------------------------------------------ donut (parts of a whole)
export function Donut({ segments, centerLabel = "detections" }) {
  const total = segments.reduce((a, s) => a + s.value, 0);
  if (total === 0) return null;
  let acc = 0;
  return (
    <div className="donut" data-testid="donut">
      <svg viewBox="0 0 42 42" role="img" aria-label={segments.map((s) => `${s.label}: ${s.value}`).join(", ")}>
        <circle cx="21" cy="21" r="15.9155" fill="none" strokeWidth="6" className="donut__track" />
        {segments.filter((s) => s.value > 0).map((s) => {
          const len = (s.value / total) * 100, off = 25 - acc;
          acc += len;
          return <circle key={s.key} cx="21" cy="21" r="15.9155" fill="none" strokeWidth="6" stroke={s.color} strokeDasharray={`${Math.max(0, len - (segments.filter((x) => x.value > 0).length > 1 ? 0.7 : 0))} ${100 - len + (segments.filter((x) => x.value > 0).length > 1 ? 0.7 : 0)}`} strokeDashoffset={off} />;
        })}
        <text x="21" y="20.5" textAnchor="middle" className="donut__num">{total}</text>
        <text x="21" y="26" textAnchor="middle" className="donut__cap">{centerLabel}</text>
      </svg>
      <ul className="donut__legend">{segments.map((s) => <li key={s.key}><span className="legend__swatch" style={{ background: s.color }} aria-hidden="true" /><span>{s.label}</span><strong>{s.value}</strong><span className="muted small">{pctText(s.value / total, 0)}</span></li>)}</ul>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ stacked horizontal bars: confirmed vs not confirmed
export function StackedBars({ rows, empty = "Nothing to show yet.", limit = 8 }) {
  if (!rows || rows.length === 0) return <p className="muted small">{empty}</p>;
  const shown = rows.slice(0, limit);
  const max = Math.max(1, ...shown.map((r) => r.total));
  return (
    <div className="stackbars" data-testid="stackbars">
      <Legend items={[["c", "Confirmed", "var(--c-healthy)"], ["u", "Not confirmed", "var(--c-unconf)"]]} />
      <ul className="stackbars__list">
        {shown.map((r) => (
          <li key={r.key || r.label} aria-label={`${r.label}: ${r.confirmed} confirmed, ${r.unconfirmed} not confirmed`}>
            <span className="stackbars__label" title={r.label}>{r.label}</span>
            <span className="stackbars__track" aria-hidden="true">
              {r.confirmed > 0 && <span className="stackbars__seg stackbars__seg--c" style={{ width: `${(r.confirmed / max) * 100}%` }} />}
              {r.unconfirmed > 0 && <span className="stackbars__seg stackbars__seg--u" style={{ width: `${(r.unconfirmed / max) * 100}%` }} />}
            </span>
            <span className="stackbars__value">{r.total}</span>
          </li>
        ))}
      </ul>
      {rows.length > limit && <p className="muted small">{rows.length - limit} more not shown; the full list is in the table below the charts.</p>}
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ histogram (confidence distribution)
export function Histogram({ bins }) {
  const [hover, setHover] = useState(null);
  const total = bins.reduce((a, b) => a + b.confirmed + b.other, 0);
  if (total === 0) return null;
  const max = Math.max(1, ...bins.map((b) => b.confirmed + b.other));
  const W = 640, H = 190, pad = { l: 30, r: 8, t: 12, b: 36 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b, bw = iw / bins.length;
  const Y = (v) => pad.t + ih - (v / max) * ih;
  const ticks = max <= 4 ? Array.from({ length: max + 1 }, (_, i) => i) : [0, Math.round(max / 2), max];
  const label = (b) => `${Math.round(b.from * 100)}–${Math.round(b.to * 100)}%`;
  return (
    <figure className="chartfig histogram" data-testid="histogram">
      <Legend items={[["c", "Confirmed", "var(--c-healthy)"], ["u", "Not confirmed", "var(--c-unconf)"]]} />
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Confidence distribution of ${total} detections in ten ranges`} onMouseLeave={() => setHover(null)}>
        {ticks.map((t) => <g key={t}><line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} className="chartfig__grid" /><text x={pad.l - 6} y={Y(t) + 3} textAnchor="end" className="chartfig__tick">{t}</text></g>)}
        {bins.map((b, i) => {
          const x = pad.l + i * bw + bw * 0.1, w = bw * 0.8, hc = (b.confirmed / max) * ih, ho = (b.other / max) * ih;
          return (
            <g key={i}>
              {b.other > 0 && <rect x={x} y={pad.t + ih - hc - ho} width={w} height={Math.max(0, ho - (b.confirmed > 0 ? 2 : 0))} rx="3" fill="var(--c-unconf)" opacity={hover === i ? 1 : 0.9} />}
              {b.confirmed > 0 && <rect x={x} y={pad.t + ih - hc} width={w} height={hc} rx="3" fill="var(--c-healthy)" opacity={hover === i ? 1 : 0.9} />}
              <rect x={pad.l + i * bw} y={pad.t} width={bw} height={ih} fill="transparent" tabIndex={0} aria-label={`${label(b)}: ${b.confirmed} confirmed, ${b.other} not confirmed`} onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} onBlur={() => setHover(null)} />
              {(i % 2 === 0) && <text x={pad.l + i * bw + bw / 2} y={H - 18} textAnchor="middle" className="chartfig__tick">{Math.round(b.from * 100)}%</text>}
            </g>
          );
        })}
        <text x={W - pad.r} y={H - 18} textAnchor="end" className="chartfig__tick">100%</text>
        <text x={pad.l + iw / 2} y={H - 4} textAnchor="middle" className="chartfig__tick">confidence score</text>
        {hover != null && (() => { const b = bins[hover], tx = Math.min(W - 190, Math.max(pad.l, pad.l + hover * bw - 70)); return <g pointerEvents="none"><rect x={tx} y={0} width={180} height={22} rx={6} className="chartfig__tip" /><text x={tx + 90} y={14} textAnchor="middle" className="chartfig__tiptext">{label(b)} · {b.confirmed + b.other} detection{b.confirmed + b.other === 1 ? "" : "s"}</text></g>; })()}
      </svg>
    </figure>
  );
}
