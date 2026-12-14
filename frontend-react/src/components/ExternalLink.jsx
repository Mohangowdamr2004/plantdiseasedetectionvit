import Icon from "./Icon.jsx";

// External links. A URL reaches an <a href> only if it is a plain https URL (no javascript:, data:, http:, file: ... , no embedded credentials). Anything else is shown as text, never as a link.
// Every external link opens in a NEW tab with rel="noopener noreferrer" (the new page cannot reach back into Plantify and receives no referrer).
const HTTPS_URL = /^https:\/\/([a-z0-9-]+\.)+[a-z]{2,}(:443)?([/?#][^\s"'<>\\]*)?$/i;   // host = letters, digits, hyphens and dots only: no credentials ("user:pw@"), no single-label hosts

export function safeHttpsUrl(value) {
  if (typeof value !== "string" || value.length > 2000 || !HTTPS_URL.test(value)) return null;
  return value;
}

export function ExternalLink({ href, children, className, title }) {
  const safe = safeHttpsUrl(href);
  if (!safe) return <span className={className}>{children}</span>;
  return (
    <a href={safe} target="_blank" rel="noopener noreferrer" className={className} title={title}>
      {children}<Icon name="external" size={14} className="extlink__icon" /><span className="sr-only"> (opens in a new tab)</span>
    </a>
  );
}

const VERIFY_TEXT = {
  page_read: "The Plantify project read this page and compared it with its knowledge base.",
  listed: "The page was located by the Plantify project; its text could not be read automatically.",
  search_page: "A search page with the crop and condition already filled in; not a page about this one disease.",
};

// "Read more about this disease": one clear button for the detected crop + condition (data: GET /api/disease-info, attached to every analysis result as `disease_info`).
export function DiseaseInfoButton({ info, tentative = false, compact = false }) {
  if (!info || !info.primary) return null;
  const p = info.primary;
  const safe = safeHttpsUrl(p.url);
  const alts = (info.alternatives || []).filter((a) => safeHttpsUrl(a.url));
  if (!safe) return null;
  return (
    <div className={`infolink ${compact ? "infolink--compact" : ""}`} data-testid="disease-info">
      <a className="btn infolink__btn" href={safe} target="_blank" rel="noopener noreferrer" data-testid="disease-info-link">
        <Icon name="external" size={18} />{info.button_label || "View disease information"}<span className="sr-only"> (opens in a new tab)</span>
      </a>
      <p className="infolink__src small">
        Source: <strong>{p.source}</strong> · {info.kind === "disease_page" ? `${info.crop} — ${info.disease}` : "search results"}
        <br /><span className="muted">{VERIFY_TEXT[p.verification] || p.verification_text}{p.link_check_text ? ` ${p.link_check_text}` : ""}</span>
      </p>
      {tentative && <p className="small muted">This is information about the <em>suggested</em> condition. The result is not confirmed.</p>}
      {!compact && alts.length > 0 && (
        <details className="infolink__more">
          <summary>More places to read about {info.is_healthy ? info.crop : "this condition"}</summary>
          <ul>{alts.map((a) => <li key={a.url}><ExternalLink href={a.url}>{a.label}</ExternalLink> <span className="muted small">— {a.source}{a.kind === "search" ? " (search)" : ""}</span></li>)}</ul>
        </details>
      )}
      {!compact && <p className="muted small">{info.note}</p>}
    </div>
  );
}
