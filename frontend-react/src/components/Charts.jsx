import { useState } from "react";

// Small, dependency-free charts for the personal dashboard. One hue (forest green), thin marks, recessive grid, every value reachable by hover / focus and by the
// text beside the chart; nothing is decorative data.

export function DailyBars({ data, label = "Analyses per day" }) {
  const [hover, setHover] = useState(null);
  const max = Math.max(1, ...data.map((d) => d.count));
  const W = 560, H = 150, pad = { l: 24, r: 6, t: 10, b: 22 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b, bw = iw / data.length;
  const ticks = max <= 4 ? Array.from({ length: max + 1 }, (_, i) => i) : [0, Math.round(max / 2), max];
  const total = data.reduce((a, d) => a + d.count, 0);
  const fmt = (iso) => new Date(`${iso}T12:00:00`).toLocaleDateString(undefined, { day: "numeric", month: "short" });
  return (
    <figure className="chartfig">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${label}: ${total} in the last ${data.length} days`} onMouseLeave={() => setHover(null)}>
        {ticks.map((t) => {
          const y = pad.t + ih - (t / max) * ih;
          return <g key={t}><line x1={pad.l} x2={W - pad.r} y1={y} y2={y} className="chartfig__grid" /><text x={pad.l - 6} y={y + 3} textAnchor="end" className="chartfig__tick">{t}</text></g>;
        })}
        {data.map((d, i) => {
          const h = (d.count / max) * ih, x = pad.l + i * bw + bw * 0.18, w = Math.max(2, bw * 0.64), y = pad.t + ih - h;
          return (
            <g key={d.date} onMouseEnter={() => setHover(i)}>
              <rect x={pad.l + i * bw} y={pad.t} width={bw} height={ih} fill="transparent" tabIndex={0} aria-label={`${fmt(d.date)}: ${d.count}`} onFocus={() => setHover(i)} onBlur={() => setHover(null)} />
              {d.count > 0 && <rect x={x} y={y} width={w} height={h} rx={Math.min(3, w / 2)} className={hover === i ? "chartfig__bar is-hover" : "chartfig__bar"} />}
            </g>
          );
        })}
        {[0, Math.floor(data.length / 2), data.length - 1].map((i) => <text key={i} x={pad.l + i * bw + bw / 2} y={H - 6} textAnchor={i === 0 ? "start" : i === data.length - 1 ? "end" : "middle"} className="chartfig__tick">{fmt(data[i].date)}</text>)}
        {hover != null && (() => {
          const d = data[hover], cx = pad.l + hover * bw + bw / 2, tx = Math.min(W - 90, Math.max(pad.l, cx - 40));
          return <g pointerEvents="none"><rect x={tx} y={0} width={86} height={22} rx={6} className="chartfig__tip" /><text x={tx + 43} y={14} textAnchor="middle" className="chartfig__tiptext">{fmt(d.date)} · {d.count}</text></g>;
        })()}
      </svg>
    </figure>
  );
}

export function HBars({ items, unit = "", empty = "Nothing to show yet." }) {
  if (!items.length) return <p className="muted small">{empty}</p>;
  const max = Math.max(1, ...items.map((i) => i.value));
  return (
    <ul className="hbars">
      {items.map((i) => (
        <li key={i.label} title={`${i.label}: ${i.value}${unit}`}>
          <span className="hbars__label">{i.label}</span>
          <span className="hbars__track"><span className="hbars__fill" style={{ width: `${(i.value / max) * 100}%` }} /></span>
          <span className="hbars__value">{i.value}{unit}</span>
        </li>
      ))}
    </ul>
  );
}

export function Ring({ percent, size = 76, label }) {
  const r = (size - 10) / 2, c = 2 * Math.PI * r;
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img" aria-label={label || `${percent}% complete`}>
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" strokeWidth="7" className="ring__track" />
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" strokeWidth="7" strokeLinecap="round" className="ring__fill" strokeDasharray={c} strokeDashoffset={c * (1 - percent / 100)} transform={`rotate(-90 ${size / 2} ${size / 2})`} />
      <text x="50%" y="50%" textAnchor="middle" dominantBaseline="central" className="ring__text">{percent}%</text>
    </svg>
  );
}
