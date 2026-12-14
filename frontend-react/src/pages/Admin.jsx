import { useCallback, useEffect, useState } from "react";
import { Navigate } from "react-router-dom";
import { api } from "../api/client.js";
import { useAuth } from "../auth/AuthContext.jsx";
import { ago, when } from "../components/tier.jsx";
import { ErrorBanner, Spinner } from "../components/widgets.jsx";

// Administration. Reachable only for accounts whose role is "admin" (the server enforces this on every /api/admin route; this page is a convenience, not the protection).
// It shows aggregate counts, a MASKED user list and the security audit log. It never shows anyone's predictions, conversations, photographs or full email addresses.
export default function Admin() {
  const { user } = useAuth();
  const [overview, setOverview] = useState(null);
  const [users, setUsers] = useState(null);
  const [audit, setAudit] = useState(null);
  const [error, setError] = useState(null);
  const load = useCallback(() => {
    setError(null);
    api.admin.overview().then(setOverview).catch(setError);
    api.admin.users().then(setUsers).catch(setError);
    api.admin.audit().then(setAudit).catch(setError);
  }, []);
  useEffect(() => { if (user && user.role === "admin") load(); }, [user, load]);
  if (!user || user.role !== "admin") return <Navigate to="/" replace />;

  const toggle = async (u) => {
    const next = u.status === "active" ? "suspended" : "active";
    if (!window.confirm(`${next === "suspended" ? "Suspend" : "Reactivate"} this account?${next === "suspended" ? " Its sessions end immediately." : ""}`)) return;
    try { await api.admin.setStatus(u.id, next); load(); } catch (e) { setError(e); }
  };
  const figs = overview ? [["Users", overview.users_total], ["New (7 days)", overview.signups_7d], ["Active sessions", overview.active_sessions], ["Saved results", overview.predictions_total],
    ["Failed sign-ins (24 h)", overview.failed_logins_24h], ["Rate-limited (24 h)", overview.rate_limited_24h], ["Accounts without a password", overview.accounts_without_password]] : [];

  return (
    <section className="container">
      <div className="page-head"><h1>Administration</h1><p className="muted">Aggregate figures and security records only. Private records (results, conversations, photographs, full email addresses) are never shown here.</p></div>
      <ErrorBanner error={error} onRetry={load} />
      {!overview && !error && <Spinner />}
      {overview && (
        <>
          <div className="kpis">{figs.map(([l, v]) => <div className="kpi" key={l}><p className="kpi__label">{l}</p><p className="kpi__value">{v}</p></div>)}</div>
        </>
      )}
      {users && (
        <section className="card"><h2>Users ({users.total})</h2>
          <div className="table-wrap"><table className="table table--stack"><thead><tr><th>Name</th><th>Username</th><th>Email</th><th>Role</th><th>Status</th><th>Joined</th><th>Last sign-in</th><th><span className="sr-only">Action</span></th></tr></thead>
            <tbody>{users.items.map((u) => (
              <tr key={u.id}><td data-label="Name">{u.name}</td><td data-label="Username">{u.username}{u.no_password ? <span className="badge badge--warn" title="No password yet: run set-password">no password</span> : null}</td><td data-label="Email">{u.email || "—"}</td><td data-label="Role">{u.role}</td>
                <td data-label="Status"><span className={`badge ${u.status === "active" ? "badge--ok" : "badge--warn"}`} style={{ marginLeft: 0 }}>{u.status}</span></td>
                <td data-label="Joined">{when(u.created_at)}</td><td data-label="Last sign-in">{u.last_login_at ? ago(u.last_login_at) : "—"}</td>
                <td data-label="Action">{u.role !== "admin" && u.id !== user.id ? <button className="btn btn--ghost btn--sm" onClick={() => toggle(u)}>{u.status === "active" ? "Suspend" : "Reactivate"}</button> : null}</td></tr>
            ))}</tbody></table></div></section>
      )}
      {audit && (
        <section className="card"><h2>Security audit log</h2>
          <div className="table-wrap"><table className="table"><thead><tr><th>When</th><th>Action</th><th>Outcome</th><th>Detail</th></tr></thead>
            <tbody>{audit.items.map((a) => <tr key={a.id}><td>{when(a.at)}</td><td>{a.action}</td><td>{a.outcome}</td><td className="wrap small">{Object.entries(a.details || {}).map(([k, v]) => `${k}: ${v}`).join(" · ")}</td></tr>)}</tbody></table></div></section>
      )}
    </section>
  );
}
