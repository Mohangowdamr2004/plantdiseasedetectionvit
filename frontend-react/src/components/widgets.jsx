import { Link } from "react-router-dom";

export function Spinner({ label = "Loading…" }) {
  return (
    <div className="spinner" role="status" aria-live="polite">
      <span className="spinner__dot" />
      <span>{label}</span>
    </div>
  );
}

export function ErrorBanner({ error, onRetry }) {
  if (!error) return null;
  const message = typeof error === "string" ? error : error.message;
  const network = typeof error !== "string" && error.code === "network";
  return (
    <div className={`banner banner--error`} role="alert">
      <strong>{network ? "Backend unavailable" : "Something went wrong"}</strong>
      <p>{message}</p>
      {onRetry && (
        <button className="btn btn--ghost" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

export function Banner({ kind = "info", title, children }) {
  return (
    <div className={`banner banner--${kind}`} role={kind === "warn" ? "alert" : "note"}>
      {title && <strong>{title}</strong>}
      <div>{children}</div>
    </div>
  );
}

export function ConfidenceBar({ value, low = false }) {
  const pct = Math.max(0, Math.min(1, value)) * 100;
  return (
    <div className="confbar" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Number(pct.toFixed(1))}
      aria-label="Prediction confidence">
      <div className={`confbar__fill ${low ? "is-low" : ""}`} style={{ width: `${pct}%` }} />
      <span className="confbar__label">{pct.toFixed(1)}%</span>
    </div>
  );
}

export function EmptyState({ title, children, action }) {
  return (
    <div className="empty">
      <h2>{title}</h2>
      <p>{children}</p>
      {action && <Link className="btn" to={action.to}>{action.label}</Link>}
    </div>
  );
}

// Minimal renderer for the assistant's answers: **bold** spans, "- " bullets, blank-line paragraphs.
// Text is rendered as React text nodes (never as HTML), so answers cannot inject markup.
export function RichText({ text }) {
  const lines = String(text || "").split("\n");
  const out = [];
  let bullets = [];
  const flush = () => {
    if (bullets.length) {
      out.push(<ul key={`u${out.length}`}>{bullets.map((b, i) => <li key={i}>{inline(b)}</li>)}</ul>);
      bullets = [];
    }
  };
  lines.forEach((line, i) => {
    if (/^\s*[-•]\s+/.test(line)) bullets.push(line.replace(/^\s*[-•]\s+/, ""));
    else {
      flush();
      if (line.trim()) out.push(<p key={`p${i}`}>{inline(line)}</p>);
    }
  });
  flush();
  return <div className="richtext">{out}</div>;
}

function inline(s) {
  return s.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
    part.startsWith("**") && part.endsWith("**") ? <strong key={i}>{part.slice(2, -2)}</strong> : part,
  );
}

export function formatDate(epochSeconds) {
  try {
    return new Date(epochSeconds * 1000).toLocaleString();
  } catch {
    return "";
  }
}

export const pct = (v, digits = 2) => (typeof v === "number" ? `${(v * 100).toFixed(digits)}%` : "n/a");
