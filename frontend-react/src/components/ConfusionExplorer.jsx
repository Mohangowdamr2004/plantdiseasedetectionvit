import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client.js";
import Icon from "./Icon.jsx";
import { Banner, Spinner } from "./widgets.jsx";

// ------------------------------------------------------------------------------------------------ helpers
export function prettyClass(raw) {
  const [crop, disease = ""] = String(raw).split("___");
  const c = crop.replace(/_/g, " ").replace(/\s+/g, " ").trim();
  const d = disease.replace(/_/g, " ").replace(/\s+/g, " ").trim();
  return { crop: c, disease: d, label: d ? `${c} · ${d}` : c };
}
const clip = (s, n) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
const hexToRgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const mix = (a, b, t) => { const A = hexToRgb(a), B = hexToRgb(b); return `rgb(${A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(",")})`; };
const lum = ([r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

// One hue per meaning, light -> dark = lower -> higher share of that disease's test images. Dark theme uses its own steps (not an inversion).
const RAMPS = {
  light: { ok: ["#e4f1e9", "#14573a"], bad: ["#fde7bd", "#9a4600"], zero: "#f3f1e9", grid: "#ffffff" },
  dark: { ok: ["#1f3b2d", "#82e0a8"], bad: ["#4c3813", "#ffb347"], zero: "#1a2822", grid: "#15211b" },
};
const MIN_VISIBLE = 0.38;           // a single mistake must be visible even though it is a tiny share of a class
const BAD_FULL = 0.05;              // mistakes darken up to 5 % of the class, then stay at full strength

function useDark() {
  const read = () => { const t = document.documentElement.getAttribute("data-theme"); return t === "dark" || (t !== "light" && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches); };
  const [dark, setDark] = useState(read);
  useEffect(() => {
    const mo = new MutationObserver(() => setDark(read()));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    const mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
    const on = () => setDark(read());
    if (mq && mq.addEventListener) mq.addEventListener("change", on);
    return () => { mo.disconnect(); if (mq && mq.removeEventListener) mq.removeEventListener("change", on); };
  }, []);
  return dark;
}

// ------------------------------------------------------------------------------------------------ the heat map
function Heatmap({ data, cell, large }) {
  const dark = useDark();
  const ramp = dark ? RAMPS.dark : RAMPS.light;
  const [hover, setHover] = useState(null);       // {i, j, x, y}
  const wrapRef = useRef(null);
  const n = data.classes.length;
  const names = useMemo(() => data.classes.map(prettyClass), [data.classes]);
  const totals = useMemo(() => data.matrix.map((r) => r.reduce((a, b) => a + b, 0)), [data.matrix]);
  const LABEL_PX = 11;
  const ML = 232, MT = 214, MR = 8, MB = 8;
  const W = ML + n * cell + MR, H = MT + n * cell + MB;
  const labelFont = cell >= 17 ? LABEL_PX : cell >= 13 ? 10 : 9;

  // vertical separators between crops (the class list is ordered by crop), to help the eye find a crop's block
  const bounds = useMemo(() => { const b = []; names.forEach((nm, i) => { if (i > 0 && nm.crop !== names[i - 1].crop) b.push(i); }); return b; }, [names]);

  const fill = (i, j) => {
    const v = data.matrix[i][j];
    if (v === 0) return ramp.zero;
    const share = v / totals[i];
    if (i === j) return mix(...ramp.ok, Math.max(0.08, share));
    return mix(...ramp.bad, MIN_VISIBLE + (1 - MIN_VISIBLE) * Math.min(1, share / BAD_FULL));
  };
  const textOn = (i, j) => { const m = fill(i, j).match(/\d+/g).map(Number); return lum(m) > 140 ? "#13211a" : "#ffffff"; };

  const locate = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const sx = W / r.width, sy = H / r.height;
    const x = (e.clientX - r.left) * sx - ML, y = (e.clientY - r.top) * sy - MT;
    const j = Math.floor(x / cell), i = Math.floor(y / cell);
    if (i < 0 || j < 0 || i >= n || j >= n) return null;
    return { i, j, x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const tip = hover && (() => {
    const { i, j } = hover, v = data.matrix[i][j], share = totals[i] ? v / totals[i] : 0;
    return { v, share, actual: names[i].label, predicted: names[j].label, correct: i === j, total: totals[i] };
  })();
  const key = (e) => {
    if (!["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Escape"].includes(e.key)) return;
    e.preventDefault();
    if (e.key === "Escape") return setHover(null);
    const cur = hover || { i: 0, j: 0 };
    const di = e.key === "ArrowDown" ? 1 : e.key === "ArrowUp" ? -1 : 0, dj = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    setHover({ i: Math.max(0, Math.min(n - 1, cur.i + di)), j: Math.max(0, Math.min(n - 1, cur.j + dj)), x: ML + (cur.j + dj + 0.5) * cell, y: MT + (cur.i + di + 0.5) * cell, kb: true });
  };

  return (
    <div className="cm__wrap" ref={wrapRef}>
      <svg className="cm__svg" width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" tabIndex={0} onKeyDown={key} onBlur={() => setHover((h) => (h && h.kb ? null : h))}
        aria-label={`Confusion matrix of ${n} diseases. Rows are the actual disease, columns the predicted disease. ${data.correct} of ${data.n_test_images} test images were classified correctly. Use the arrow keys to read cells, or the list of mistakes below.`}
        onMouseMove={(e) => setHover(locate(e))} onMouseLeave={() => setHover(null)}>
        <text x={ML + (n * cell) / 2} y={14} textAnchor="middle" className="cm__axis">Predicted disease →</text>
        <text transform={`translate(14 ${MT + (n * cell) / 2}) rotate(-90)`} textAnchor="middle" className="cm__axis">Actual disease →</text>
        {names.map((nm, k) => (
          <g key={`c${k}`}>
            <text transform={`translate(${ML + k * cell + cell / 2 + labelFont / 3} ${MT - 6}) rotate(-90)`} textAnchor="start" className={`cm__tick ${hover && hover.j === k ? "is-hot" : ""}`} style={{ fontSize: labelFont }}>{clip(nm.label, 36)}</text>
            <text x={ML - 6} y={MT + k * cell + cell / 2 + labelFont / 3} textAnchor="end" className={`cm__tick ${hover && hover.i === k ? "is-hot" : ""}`} style={{ fontSize: labelFont }}>{clip(nm.label, 36)}</text>
          </g>
        ))}
        {data.matrix.map((row, i) => row.map((v, j) => (
          <rect key={`${i}-${j}`} x={ML + j * cell + 0.5} y={MT + i * cell + 0.5} width={cell - 1} height={cell - 1} rx={Math.min(3, cell / 6)} fill={fill(i, j)} />
        )))}
        {cell >= 18 && data.matrix.map((row, i) => row.map((v, j) => ((v > 0 && (i !== j || cell >= 30)) ? (
          <text key={`t${i}-${j}`} x={ML + j * cell + cell / 2} y={MT + i * cell + cell / 2 + 3.5} textAnchor="middle" className="cm__num" style={{ fill: textOn(i, j), fontSize: cell >= 26 ? 11 : 9.5 }}>{v}</text>
        ) : null)))}
        {bounds.map((b) => <g key={b} className="cm__bound"><line x1={ML + b * cell} x2={ML + b * cell} y1={MT - 4} y2={MT + n * cell} /><line y1={MT + b * cell} y2={MT + b * cell} x1={ML - 4} x2={ML + n * cell} /></g>)}
        {hover && <g pointerEvents="none"><rect x={ML} y={MT + hover.i * cell} width={n * cell} height={cell} className="cm__band" /><rect x={ML + hover.j * cell} y={MT} width={cell} height={n * cell} className="cm__band" />
          <rect x={ML + hover.j * cell} y={MT + hover.i * cell} width={cell} height={cell} className="cm__cursor" rx={3} /></g>}
      </svg>
      {tip && (
        <div className="cm__tip" role="status" style={{ left: Math.min(hover.x + 14, (wrapRef.current ? wrapRef.current.scrollWidth : W) - 280), top: hover.y + 14 }}>
          <p><span className="cm__tipkey">Actual</span> {tip.actual}</p>
          <p><span className="cm__tipkey">Predicted</span> {tip.predicted}</p>
          <p className="cm__tipval">{tip.correct ? `Correct: ${tip.v} of ${tip.total} test images (${(tip.share * 100).toFixed(1)}%)` : tip.v === 0 ? "No test image was mixed up this way (0)" : `Mistake: ${tip.v} ${tip.v === 1 ? "image" : "images"} (${(tip.share * 100).toFixed(1)}% of the ${tip.total} ${tip.actual} test images)`}</p>
        </div>
      )}
    </div>
  );
}

function Legend() {
  const dark = useDark();
  const r = dark ? RAMPS.dark : RAMPS.light;
  const grad = (pair) => `linear-gradient(90deg, ${mix(...pair, 0)}, ${mix(...pair, 1)})`;
  return (
    <ul className="cm__legend" aria-label="Colour legend">
      <li><span className="cm__swatch" style={{ background: grad(r.ok) }} /><span><strong>Correct</strong> (diagonal): darker = a larger share of that disease’s test images was recognised <small>0% → 100%</small></span></li>
      <li><span className="cm__swatch" style={{ background: grad([r.bad[0], r.bad[1]]) }} /><span><strong>Mistake</strong> (off the diagonal): darker = a larger share was mixed up <small>one image → 5% or more</small></span></li>
      <li><span className="cm__swatch cm__swatch--zero" style={{ background: r.zero }} /><span><strong>Empty</strong>: no test image fell into this cell</span></li>
    </ul>
  );
}

// ------------------------------------------------------------------------------------------------ the explorer
const ORDER = ["vit", "mobilenetv2", "cnn"];

export default function ConfusionExplorer({ models }) {
  const available = useMemo(() => ORDER.map((k) => (models || []).find((m) => m.key === k)).filter(Boolean), [models]);
  const [sel, setSel] = useState(available.length ? available[0].key : null);
  const [cache, setCache] = useState({});            // eval_name -> {data} | {error}
  const [cell, setCell] = useState(null);             // null = fit to the container
  const [full, setFull] = useState(false);
  const [fitCell, setFitCell] = useState(20);
  const hostRef = useRef(null);
  const chosen = available.find((m) => m.key === sel) || available[0];
  const entry = chosen ? cache[chosen.eval_name] : null;

  useEffect(() => {
    if (!chosen || cache[chosen.eval_name]) return;
    api.confusionMatrixData(chosen.eval_name)
      .then((d) => setCache((c) => ({ ...c, [chosen.eval_name]: Array.isArray(d && d.matrix) && Array.isArray(d.classes) && d.matrix.length === d.classes.length ? { data: d } : { error: "The stored matrix could not be read." } })))
      .catch((e) => setCache((c) => ({ ...c, [chosen.eval_name]: { error: e.message } })));
  }, [chosen, cache]);

  const measure = useCallback(() => {
    const w = hostRef.current ? hostRef.current.clientWidth : 0;
    if (w) setFitCell(Math.max(13, Math.min(full ? 30 : 24, Math.floor((w - 232 - 16) / 36))));
  }, [full]);
  useEffect(() => {
    measure();
    if (typeof ResizeObserver === "undefined" || !hostRef.current) return undefined;
    const ro = new ResizeObserver(measure);
    ro.observe(hostRef.current);
    return () => ro.disconnect();
  }, [measure, entry]);
  useEffect(() => {
    if (!full) return undefined;
    const esc = (e) => { if (e.key === "Escape") setFull(false); };
    document.addEventListener("keydown", esc);
    document.body.style.overflow = "hidden";
    return () => { document.removeEventListener("keydown", esc); document.body.style.overflow = ""; };
  }, [full]);
  if (!available.length) return null;

  const px = cell || fitCell;
  const data = entry && entry.data;
  const mistakes = data ? data.mistakes || [] : [];
  const wrong = data ? data.n_test_images - data.correct : 0;
  const top3 = mistakes.slice(0, 3), rest = mistakes.slice(3);
  const label = (m) => (m.key === "cnn" ? `${m.label} (archived)` : m.label);

  const body = (
    <>
      <div className="cm__toolbar">
        <div className="seg" role="tablist" aria-label="Choose a model">
          {available.map((m) => (
            <button key={m.key} role="tab" type="button" aria-selected={m.key === chosen.key} className={m.key === chosen.key ? "is-active" : ""} onClick={() => { setSel(m.key); setCell(null); }}>{label(m)}</button>
          ))}
        </div>
        <div className="cm__tools" role="group" aria-label="Zoom">
          <button type="button" className="btn btn--ghost btn--icon" aria-label="Zoom out" onClick={() => setCell(Math.max(10, px - 3))} disabled={px <= 10}><Icon name="zoomout" size={18} /></button>
          <button type="button" className="btn btn--ghost btn--sm" onClick={() => setCell(null)} disabled={cell === null}>Fit</button>
          <button type="button" className="btn btn--ghost btn--icon" aria-label="Zoom in" onClick={() => setCell(Math.min(40, px + 3))} disabled={px >= 40}><Icon name="zoomin" size={18} /></button>
          <button type="button" className="btn btn--ghost btn--sm" onClick={() => setFull(!full)} aria-pressed={full}><Icon name={full ? "x" : "expand"} size={16} />{full ? "Close" : "Full screen"}</button>
        </div>
      </div>

      {!entry && <Spinner label={`Loading the ${chosen.label} matrix…`} />}
      {entry && entry.error && <Banner kind="warn" title="Matrix unavailable">{entry.error}</Banner>}
      {data && (
        <>
          <p className="cm__summary"><strong>{label(chosen)}</strong> · {data.n_test_images.toLocaleString()} laboratory test images · <strong>{data.correct.toLocaleString()}</strong> correct · <strong>{wrong.toLocaleString()}</strong> {wrong === 1 ? "mistake" : "mistakes"} <span className="badge badge--muted">laboratory test split</span></p>
          <div className="cm__scroll" ref={hostRef} tabIndex={-1}><Heatmap data={data} cell={px} large={full} /></div>
          <Legend />
          <div className="cm__explain">
            <h3>How to read this chart</h3>
            <ul>
              <li><strong>Each row is a real disease</strong> (the “Actual disease” side). <strong>Each column is what the model said</strong> (the “Predicted disease” side).</li>
              <li><strong>Cells on the diagonal</strong> (top-left to bottom-right) are <strong>correct predictions</strong>. <strong>Cells off the diagonal</strong> are <strong>mistakes</strong>.</li>
              <li><strong>Darker cells</strong> mean a <strong>higher proportion</strong> of that disease’s images; <strong>lighter cells</strong> a <strong>lower proportion</strong>. Hover (or use the arrow keys) to see the exact count.</li>
              <li>A nearly empty chart apart from the diagonal means the model rarely confuses diseases <em>in these laboratory photographs</em>. It says nothing about field photographs.</li>
            </ul>
          </div>
          <div className="cm__mistakes">
            <h3>{mistakes.length === 0 ? "No mistakes on this test split" : "The three biggest mix-ups"}</h3>
            {top3.length > 0 && (
              <ol className="mixups">
                {top3.map((m, i) => (
                  <li key={i}><span className="mixups__count">{m.count}<small>{m.count === 1 ? "image" : "images"}</small></span>
                    <span><strong>{prettyClass(m.actual).label}</strong><span className="mixups__arrow" aria-label="was predicted as"> → </span><strong>{prettyClass(m.predicted).label}</strong>
                      <small>{((m.count / m.actual_total) * 100).toFixed(1)}% of the {m.actual_total} {prettyClass(m.actual).label} test images</small></span></li>
                ))}
              </ol>
            )}
            {rest.length > 0 && (
              <details className="cm__more">
                <summary>Show all remaining mistakes ({rest.length})</summary>
                <ul className="cm__list">{rest.map((m, i) => <li key={i}><span className="cm__n">{m.count}</span><span>{prettyClass(m.actual).label} <span aria-label="was predicted as">→</span> {prettyClass(m.predicted).label}</span></li>)}</ul>
              </details>
            )}
          </div>
        </>
      )}
    </>
  );

  if (full) {
    return (
      <div className="cm__full" role="dialog" aria-modal="true" aria-label="Confusion matrix, full screen">
        <div className="cm__fullinner">{body}</div>
      </div>
    );
  }
  return <div className="cm">{body}</div>;
}
