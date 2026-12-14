import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api/client.js";
import Icon from "../components/Icon.jsx";
import { TIER_KEYS, TIER_META, TierBadge, fmtMs, fmtPct, when } from "../components/tier.jsx";
import { ReportView } from "../components/DetectionReport.jsx";
import { EmptyState, ErrorBanner, Spinner } from "../components/widgets.jsx";

const SORTS = [["date", "Date"], ["confidence", "Confidence"], ["crop", "Crop"], ["disease", "Disease"], ["tier", "Outcome"], ["time", "Processing time"]];

function useDebounced(value, ms = 300) {
  const [v, setV] = useState(value);
  useEffect(() => { const t = setTimeout(() => setV(value), ms); return () => clearTimeout(t); }, [value, ms]);
  return v;
}

// ------------------------------------------------------------------------------------------------ list
export function MyHistory() {
  const [q, setQ] = useState("");
  const [crop, setCrop] = useState("");
  const [tier, setTier] = useState("");
  const [sort, setSort] = useState("date");
  const [order, setOrder] = useState("desc");
  const [page, setPage] = useState(1);
  const [per, setPer] = useState(10);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const dq = useDebounced(q);
  const everLoaded = useRef(false);
  useEffect(() => { setPage(1); }, [dq, crop, tier, sort, order, per]);

  const load = useCallback(() => {
    setError(null);
    setBusy(true);
    api.me.predictions({ q: dq, crop, tier, sort, order, page, per_page: per }).then((d) => { setData(d); everLoaded.current = true; }).catch(setError).finally(() => setBusy(false));
  }, [dq, crop, tier, sort, order, page, per]);
  useEffect(load, [load]);

  const remove = async (id) => {
    if (!window.confirm("Remove this entry from your history? This cannot be undone.")) return;
    try { await api.me.deletePrediction(id); load(); } catch (e) { setError(e); }
  };
  const clearAll = async () => {
    if (!window.confirm("Delete ALL of your saved results and any photographs you chose to keep? This cannot be undone.")) return;
    try { await api.me.clearPredictions(); setQ(""); setCrop(""); setTier(""); load(); } catch (e) { setError(e); }
  };
  const filtered = Boolean(dq || crop || tier);

  return (
    <section className="container">
      <div className="page-head">
        <div className="row"><h1>My history</h1><span className="row__actions"><Link className="btn btn--ghost" to="/analytics"><Icon name="chart" size={18} />Analytics</Link>{data && data.total > 0 && !filtered && <button className="btn btn--ghost" onClick={clearAll}><Icon name="trash" size={18} />Clear all</button>}</span></div>
        <p className="muted">Results saved to your account. Photographs are not stored unless you turned on image retention in Settings; an entry without a photograph is still a complete record of the result.</p>
      </div>
      <ErrorBanner error={error} onRetry={load} />

      <div className="toolbar" role="search" aria-label="Filter your history">
        <label className="toolbar__search"><Icon name="search" size={18} /><span className="sr-only">Search</span>
          <input type="search" placeholder="Search crop, disease or file name" value={q} onChange={(e) => setQ(e.target.value)} maxLength={80} /></label>
        <label><span className="sr-only">Crop</span>
          <select value={crop} onChange={(e) => setCrop(e.target.value)} aria-label="Filter by crop"><option value="">All crops</option>{((data && data.crops) || []).map((c) => <option key={c}>{c}</option>)}</select></label>
        <label><span className="sr-only">Outcome</span>
          <select value={tier} onChange={(e) => setTier(e.target.value)} aria-label="Filter by outcome"><option value="">All outcomes</option>{TIER_KEYS.map((k) => <option key={k} value={k}>{TIER_META[k].label}</option>)}</select></label>
        <label><span className="sr-only">Sort by</span>
          <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort by">{SORTS.map(([k, l]) => <option key={k} value={k}>Sort: {l}</option>)}</select></label>
        <button type="button" className="btn btn--ghost btn--icon" onClick={() => setOrder(order === "desc" ? "asc" : "desc")} aria-label={`Order: ${order === "desc" ? "newest / highest first" : "oldest / lowest first"}. Click to reverse.`}>
          <span aria-hidden="true">{order === "desc" ? "↓" : "↑"}</span></button>
        {filtered && <button type="button" className="link" onClick={() => { setQ(""); setCrop(""); setTier(""); }}>Reset filters</button>}
      </div>

      {!data && !error && <Spinner label="Loading your history…" />}
      {data && data.total === 0 && !filtered && (
        <EmptyState title="No saved results yet" action={{ to: "/detect", label: "Analyse a leaf" }}>Every photograph you analyse while signed in is saved here with its outcome, confidence and processing time.</EmptyState>
      )}
      {data && data.total === 0 && filtered && <EmptyState title="No results match your filters">Try a different search, or reset the filters.</EmptyState>}
      {data && data.total > 0 && (
        <div className={`card table-wrap ${busy ? "is-busy" : ""}`}>
          <table className="table table--stack">
            <thead><tr><th>Crop</th><th>Condition</th><th>Outcome</th><th>Confidence</th><th>Date</th><th>Processing</th><th>Photo</th><th><span className="sr-only">Actions</span></th></tr></thead>
            <tbody>
              {data.items.map((h) => (
                <tr key={h.id}>
                  <td data-label="Crop">{h.crop || "—"}</td>
                  <td data-label="Condition"><Link to={`/history/${h.id}`}><strong>{h.disease || "No diagnosis"}</strong></Link>{h.filename ? <small>{h.filename}</small> : null}</td>
                  <td data-label="Outcome"><TierBadge tier={h.tier} /></td>
                  <td data-label="Confidence" title="The system's score for this result; not accuracy and not severity">{fmtPct(h.fused_confidence, 1)}</td>
                  <td data-label="Date">{when(h.created_at)}</td>
                  <td data-label="Processing">{fmtMs(h.processing_ms)}</td>
                  <td data-label="Photo">{h.image_retained ? <span className="badge badge--ok" style={{ marginLeft: 0 }}>kept</span> : <span className="muted small">not kept</span>}</td>
                  <td data-label="Actions"><div className="actions__row">
                    <Link className="btn btn--ghost btn--sm" to={`/history/${h.id}`}>Open</Link>
                    <button className="btn btn--ghost btn--sm btn--danger" onClick={() => remove(h.id)} aria-label={`Remove ${h.disease || "entry"} from ${when(h.created_at)}`}>Remove</button>
                  </div></td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="pager">
            <span className="muted small">{data.total} {data.total === 1 ? "result" : "results"}{filtered ? " match" : ""} · page {data.page} of {data.pages}</span>
            <span className="pager__btns">
              <label className="small muted">Per page <select value={per} onChange={(e) => setPer(Number(e.target.value))}>{[10, 25, 50].map((n) => <option key={n}>{n}</option>)}</select></label>
              <button className="btn btn--ghost btn--sm" disabled={page <= 1} onClick={() => setPage(page - 1)}>Previous</button>
              <button className="btn btn--ghost btn--sm" disabled={page >= data.pages} onClick={() => setPage(page + 1)}>Next</button>
            </span>
          </div>
        </div>
      )}
    </section>
  );
}

// ------------------------------------------------------------------------------------------------ one stored result = its own report
export function HistoryDetail() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { setReport(null); setError(null); api.me.report(id).then(setReport).catch(setError); }, [id]);

  if (error) return <section className="container narrow"><p className="crumbs"><Link to="/history">← My history</Link></p>{error.status === 404 ? <EmptyState title="Result not found" action={{ to: "/history", label: "Back to history" }}>This result does not exist in your account (it may have been removed).</EmptyState> : <ErrorBanner error={error} />}</section>;
  if (!report) return <section className="container narrow"><Spinner label="Loading report…" /></section>;
  const remove = async () => {
    if (!window.confirm("Remove this result from your history?")) return;
    try { await api.me.deletePrediction(report.id); navigate("/history", { replace: true }); } catch (e) { setError(e); }
  };
  return (
    <section className="container narrow">
      <p className="crumbs"><Link to="/history">← My history</Link> · <Link to="/analytics">My analytics</Link></p>
      <ReportView report={report} onRemove={remove} />
    </section>
  );
}
