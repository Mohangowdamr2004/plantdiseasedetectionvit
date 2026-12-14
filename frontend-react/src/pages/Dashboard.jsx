import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api/client.js";
import { useAuth } from "../auth/AuthContext.jsx";
import { DailyBars, HBars, Ring } from "../components/Charts.jsx";
import Icon from "../components/Icon.jsx";
import { TIER_META, TierBadge, ago, fmtMs, fmtPct } from "../components/tier.jsx";
import { ErrorBanner, Spinner } from "../components/widgets.jsx";

const greeting = () => { const h = new Date().getHours(); return h < 5 ? "Good evening" : h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening"; };
const EVENT_ICON = { registration: "sparkle", login: "user", logout: "logout", profile_update: "edit", photo_update: "image", settings_update: "settings", password_change: "lock", identity_update: "user",
  prediction_completed: "detect", prediction_failed: "warning", assistant_conversation: "assistant", assistant_message: "assistant", history_access: "history", history_delete: "trash",
  conversation_delete: "trash", data_export: "download", session_revoked: "shield" };

function Kpi({ icon, label, value, def }) {
  return (
    <div className="kpi kpi--icon">
      <span className="kpi__icon"><Icon name={icon} size={22} /></span>
      <div><p className="kpi__label">{label}</p><p className="kpi__value">{value}</p><p className="kpi__def">{def}</p></div>
    </div>
  );
}

// The signed-in dashboard. Every figure is a query over THIS account's own records (GET /api/me/dashboard); nothing is estimated, sampled or invented.
export default function Dashboard() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [health, setHealth] = useState(null);
  const pick = useRef(null);
  const load = useCallback(() => {
    setError(null);
    api.me.dashboard().then(setData).catch(setError);
    api.health().then(setHealth).catch(() => {});
  }, []);
  useEffect(load, [load]);

  const first = (user.full_name || "").split(" ")[0];
  const comp = (data && data.profile_completion) || user.profile_completion;
  const tiers = data ? Object.entries(data.by_tier).sort((a, b) => b[1] - a[1]).map(([k, v]) => ({ label: (TIER_META[k] || { label: k }).label, value: v })) : [];

  return (
    <div className="container">
      <section className="welcome welcome--personal" aria-labelledby="welcome-title">
        <div>
          <p className="eyebrow" style={{ color: "#a8e0bb" }}>{new Date().toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" })}</p>
          <h1 id="welcome-title">{greeting()}, {first}.</h1>
          <p>{data && data.total_analyses > 0 ? `You have analysed ${data.total_analyses} ${data.total_analyses === 1 ? "photograph" : "photographs"} so far.` : "Your dashboard is ready. Analyse your first leaf to see your results here."}</p>
        </div>
        <div className="welcome__actions">
          <button className="btn btn--light btn--lg" onClick={() => pick.current && pick.current.click()}><Icon name="upload" size={20} />Quick analysis</button>
          <Link className="btn btn--outline btn--lg" to="/capture"><Icon name="camera" size={20} />Use camera</Link>
          <input ref={pick} type="file" accept="image/jpeg,image/png,image/webp" hidden aria-label="Choose a leaf photograph for quick analysis"
            onChange={(e) => { const f = e.target.files[0]; if (f) navigate("/detect", { state: { file: f } }); }} />
        </div>
      </section>

      <div style={{ marginTop: "1rem" }}><ErrorBanner error={error} onRetry={load} /></div>
      {!data && !error && <Spinner label="Loading your dashboard…" />}

      {data && (
        <>
          <div className="kpis" aria-label="Your figures">
            <Kpi icon="detect" label="Analyses" value={data.total_analyses} def="Photographs you have analysed (saved to your account)." />
            <Kpi icon="history" label="Last 30 days" value={data.analyses_last_30_days} def="Analyses saved in the last 30 days." />
            <Kpi icon="assistant" label="Conversations" value={data.conversation_count} def="Assistant conversations in your account." />
            <Kpi icon="sparkle" label="Typical speed" value={fmtMs(data.average_processing_ms)} def="Average processing time per analysis." />
          </div>

          <div className="dash-cols">
            <section className="card" aria-labelledby="trend-title">
              <div className="row"><h2 id="trend-title">Your analyses, last 30 days</h2><span className="row__actions"><Link className="small" to="/analytics">Analytics</Link><Link className="small" to="/history">Open history</Link></span></div>
              {data.total_analyses === 0 ? <p className="muted">No analyses yet. <Link to="/detect">Analyse a leaf</Link> and your activity will appear here.</p> : <DailyBars data={data.daily_counts} />}
            </section>
            <section className="card profilecard" aria-labelledby="comp-title">
              <h2 id="comp-title">Profile completion</h2>
              <div className="profilecard__body">
                <Ring percent={comp.percent} />
                <div>
                  {comp.missing.length === 0 ? <p>Your profile is complete.</p> : <><p className="small muted">Still to add:</p><ul className="small profilecard__missing">{comp.missing.slice(0, 4).map((m) => <li key={m}>{m}</li>)}</ul></>}
                  <Link className="btn btn--ghost" to="/profile">{comp.missing.length ? "Complete profile" : "View profile"}</Link>
                </div>
              </div>
            </section>
          </div>

          <div className="dash-cols dash-cols--even">
            <section className="card" aria-labelledby="crops-title">
              <h2 id="crops-title">Crops you analyse most</h2>
              <HBars items={data.frequent_crops.map((c) => ({ label: c.crop, value: c.count }))} empty="Your most frequently analysed crops will appear here." />
              {tiers.length > 0 && <><h3 className="subhead">Outcomes</h3><HBars items={tiers} /></>}
            </section>
            <section className="card" aria-labelledby="recent-title">
              <div className="row"><h2 id="recent-title">Recent predictions</h2><Link className="small" to="/history">View all</Link></div>
              {data.recent_predictions.length === 0 ? <p className="muted">Nothing yet. <Link to="/detect">Analyse a leaf</Link>.</p> : (
                <ul className="activity">
                  {data.recent_predictions.map((p) => (
                    <li key={p.id}>
                      <span><Link to={`/history/${p.id}`}><strong>{p.disease || "No diagnosis"}</strong></Link><span className="activity__meta">{p.crop || "Unsuitable image"} · {ago(p.created_at)}</span></span>
                      <span className="activity__end"><TierBadge tier={p.tier} /><small className="muted">{fmtPct(p.fused_confidence, 0)}</small></span>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>

          <div className="dash-cols dash-cols--even">
            <section className="card" aria-labelledby="conv-title">
              <div className="row"><h2 id="conv-title">Recent conversations</h2><Link className="small" to="/assistant">Open assistant</Link></div>
              {data.recent_conversations.length === 0 ? <p className="muted">You have not asked the assistant anything yet. <Link to="/assistant">Ask a question</Link>.</p> : (
                <ul className="activity">
                  {data.recent_conversations.map((c) => <li key={c.id}><span><Link to="/assistant" state={{ open: c.id }}><strong>{c.title}</strong></Link><span className="activity__meta">{ago(c.updated_at)}</span></span><Icon name="chevron" size={18} /></li>)}
                </ul>
              )}
            </section>
            <section className="card" aria-labelledby="act-title">
              <h2 id="act-title">Your activity</h2>
              <ol className="timeline">
                {data.activity.map((a) => (
                  <li key={a.id}><span className="timeline__dot"><Icon name={EVENT_ICON[a.event] || "about"} size={16} /></span>
                    <span><strong>{a.label}</strong>{a.details && a.details.tier ? <span className="activity__meta"> · {(TIER_META[a.details.tier] || {}).label || a.details.tier}{a.details.crop ? ` · ${a.details.crop}` : ""}</span> : null}<span className="activity__meta">{ago(a.at)}</span></span></li>
                ))}
              </ol>
            </section>
          </div>

          <section className="card" aria-labelledby="status-title">
            <h2 id="status-title">System status</h2>
            <ul className="status-list status-list--inline">
              {health && health.status && <li><span><span className="dot" aria-hidden="true" />Backend</span><span>{health.status} · {health.device}</span></li>}
              {health && health.image_aware_analysis && <li><span>Evidence-checked analysis</span><span className={`badge ${health.image_aware_analysis.available ? "badge--ok" : "badge--muted"}`}>{health.image_aware_analysis.available ? "ready" : "unavailable"}</span></li>}
              {health && health.knowledge_base_documents != null && <li><span>Knowledge base</span><span>{health.knowledge_base_documents} documents</span></li>}
            </ul>
            <p className="muted small">Models load into memory on first use, so the first analysis after start-up is slower.</p>
          </section>
        </>
      )}
    </div>
  );
}
