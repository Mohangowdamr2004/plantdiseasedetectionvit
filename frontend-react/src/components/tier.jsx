export const TIER_META = {
  CONFIRMED: { label: "Confirmed", kind: "ok" },
  PROBABLE: { label: "Probable", kind: "info" },
  UNCERTAIN: { label: "Uncertain", kind: "warn" },
  UNSUPPORTED: { label: "Possibly unsupported", kind: "warn" },
  UNSUITABLE: { label: "Unsuitable image", kind: "err" },
  SINGLE_MODEL: { label: "Single model", kind: "muted" },
};
export const TIER_KEYS = Object.keys(TIER_META);

// A status is never shown by colour alone: the label is always text.
export function TierBadge({ tier }) {
  const m = TIER_META[tier] || { label: tier || "Unknown", kind: "muted" };
  return <span className={`badge badge--${m.kind === "ok" ? "ok" : m.kind === "warn" ? "warn" : m.kind === "err" ? "danger" : m.kind === "info" ? "info" : "muted"}`} style={{ marginLeft: 0 }}>{m.label}</span>;
}

export const fmtMs = (ms) => (typeof ms !== "number" ? "n/a" : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);
export const fmtPct = (v, d = 1) => (typeof v === "number" ? `${(v * 100).toFixed(d)}%` : "—");
export const when = (epoch) => { try { return new Date(epoch * 1000).toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" }); } catch { return ""; } };
export const ago = (epoch) => {
  const s = Math.max(0, Date.now() / 1000 - epoch);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  if (s < 86400 * 7) return `${Math.floor(s / 86400)} d ago`;
  return when(epoch);
};
