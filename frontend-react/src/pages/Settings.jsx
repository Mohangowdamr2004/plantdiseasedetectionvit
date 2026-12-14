import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api/client.js";
import { applyTheme, rememberTheme, useAuth } from "../auth/AuthContext.jsx";
import { EMAIL_SHAPE, Field, PASSWORD_MIN, PasswordField, StrengthHint, USERNAME_SHAPE, fieldErrors } from "../components/AuthParts.jsx";
import Icon from "../components/Icon.jsx";
import { ago } from "../components/tier.jsx";
import { Banner, ErrorBanner, Spinner } from "../components/widgets.jsx";
import { LANGUAGES } from "../constants.js";

// "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ... Edg/120" -> "Edge on Windows" (display only; the raw user agent is not shown)
export function friendlyDevice(ua) {
  const s = String(ua || "");
  if (!s) return "Unknown browser";
  const browser = /Edg\//.test(s) ? "Edge" : /OPR\/|Opera/.test(s) ? "Opera" : /Firefox\//.test(s) ? "Firefox" : /Chrome\//.test(s) ? "Chrome" : /Safari\//.test(s) ? "Safari" : "Browser";
  const os = /Android/.test(s) ? "Android" : /iPhone|iPad|iOS/.test(s) ? "iOS" : /Windows/.test(s) ? "Windows" : /Mac OS X|Macintosh/.test(s) ? "macOS" : /Linux/.test(s) ? "Linux" : "";
  return os ? `${browser} on ${os}` : browser;
}

function Toggle({ checked, onChange, label, hint, disabled }) {
  return (
    <label className="switch">
      <span className="switch__text"><strong>{label}</strong>{hint && <small className="muted">{hint}</small>}</span>
      <input type="checkbox" role="switch" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className="switch__track" aria-hidden="true"><span /></span>
    </label>
  );
}

// ------------------------------------------------------------------------------------------------ username and email (needs the current password)
function IdentityCard({ user, setUser }) {
  const [username, setUsername] = useState(user.username);
  const [email, setEmail] = useState(user.email || "");
  const [pw, setPw] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [saved, setSaved] = useState(false);
  const changed = username.trim().toLowerCase() !== user.username || email.trim().toLowerCase() !== (user.email || "");
  const valid = USERNAME_SHAPE.test(username.trim()) && EMAIL_SHAPE.test(email.trim());
  const server = fieldErrors(error);
  const save = async (e) => {
    e.preventDefault();
    if (!changed || !valid || !pw || busy) return;
    setBusy(true); setError(null); setSaved(false);
    try {
      const body = { currentPassword: pw };
      if (username.trim().toLowerCase() !== user.username) body.username = username.trim();
      if (email.trim().toLowerCase() !== (user.email || "")) body.email = email.trim();
      const updated = await api.account.updateIdentity(body);
      setUser(updated); setUsername(updated.username); setEmail(updated.email || ""); setSaved(true);
    } catch (err) { setError(err); } finally { setPw(""); setBusy(false); }
  };
  return (
    <section className="card" aria-labelledby="identity-title">
      <h2 id="identity-title">Username and email</h2>
      <p className="muted small">Your username or email address signs you in. Changing either asks for your current password.</p>
      <form onSubmit={save} noValidate>
        <div className="formgrid">
          <Field label="Username" error={(username && !USERNAME_SHAPE.test(username.trim()) ? "3-30 characters: letters, digits, dots, hyphens or underscores." : null) || server.username}>
            <input value={username} onChange={(e) => { setUsername(e.target.value); setSaved(false); }} autoComplete="username" autoCapitalize="none" spellCheck={false} maxLength={30} />
          </Field>
          <Field label="Email address" error={(email && !EMAIL_SHAPE.test(email.trim()) ? "Enter a valid email address." : null) || server.email}>
            <input type="email" value={email} onChange={(e) => { setEmail(e.target.value); setSaved(false); }} autoComplete="email" />
          </Field>
        </div>
        {changed && <PasswordField label="Current password" value={pw} onChange={setPw} autoComplete="current-password" error={server.current_password} />}
        {server.general && <p className="field-error" role="alert">{server.general}</p>}
        <div className="form-actions">
          <button className="btn" type="submit" disabled={!changed || !valid || !pw || busy}>{busy ? "Saving…" : "Save username / email"}</button>
          {saved && !changed && <span className="saved" role="status"><Icon name="check" size={18} /> Saved</span>}
        </div>
      </form>
    </section>
  );
}

// ------------------------------------------------------------------------------------------------ change password
function PasswordCard() {
  const [cur, setCur] = useState("");
  const [next, setNext] = useState("");
  const [again, setAgain] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [done, setDone] = useState(null);
  const mismatch = again && again !== next ? "The two new passwords do not match." : null;
  const ready = cur && next.length >= PASSWORD_MIN && again === next;
  const server = fieldErrors(error);
  const save = async (e) => {
    e.preventDefault();
    if (!ready || busy) return;
    setBusy(true); setError(null); setDone(null);
    try {
      const r = await api.account.changePassword({ currentPassword: cur, newPassword: next, confirmPassword: again });
      setDone(r.other_sessions_signed_out);
      setNext(""); setAgain("");
    } catch (err) { setError(err); } finally { setCur(""); setBusy(false); }
  };
  return (
    <section className="card" aria-labelledby="password-title">
      <h2 id="password-title">Change password</h2>
      <p className="muted small">Choose a long, unique password. Every other device is signed out when you change it; this one stays signed in.</p>
      <form onSubmit={save} noValidate>
        <PasswordField label="Current password" value={cur} onChange={setCur} autoComplete="current-password" error={server.current_password} />
        <PasswordField label="New password" value={next} onChange={setNext} autoComplete="new-password" error={server.new_password || server.password} />
        <StrengthHint password={next} />
        <PasswordField label="Confirm new password" value={again} onChange={setAgain} autoComplete="new-password" error={mismatch || server.confirm_password} />
        {server.general && <p className="field-error" role="alert">{server.general}</p>}
        <div className="form-actions">
          <button className="btn" type="submit" disabled={!ready || busy}>{busy ? "Changing…" : "Change password"}</button>
          {done !== null && <span className="saved" role="status"><Icon name="check" size={18} /> Password changed{done > 0 ? `; ${done} other ${done === 1 ? "device was" : "devices were"} signed out` : ""}</span>}
        </div>
      </form>
    </section>
  );
}

// ------------------------------------------------------------------------------------------------ permanent deletion (typed word + current password)
function DeleteCard() {
  const { signOut } = useAuth();
  const navigate = useNavigate();
  const [typed, setTyped] = useState("");
  const [pw, setPw] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const remove = async (e) => {
    e.preventDefault();
    if (typed !== "DELETE" || !pw || busy) return;
    setBusy(true); setError(null);
    try { await api.account.deleteAccount({ password: pw }); await signOut(); navigate("/", { replace: true }); }
    catch (err) { setError(err); setPw(""); } finally { setBusy(false); }
  };
  return (
    <section className="card card--danger" aria-labelledby="delete-title">
      <h2 id="delete-title">Delete my account</h2>
      <p>This permanently removes your profile, saved results, retained photographs, assistant conversations and activity log. It cannot be undone. A short security record (with no email address) is kept as described in the privacy notice.</p>
      <form onSubmit={remove} noValidate>
        <label className="field"><span>Type <strong>DELETE</strong> to enable the button</span><input value={typed} onChange={(e) => setTyped(e.target.value)} autoComplete="off" /></label>
        <PasswordField label="Your password" value={pw} onChange={setPw} autoComplete="current-password" required={false} />
        <ErrorBanner error={error} />
        <button className="btn btn--danger" type="submit" disabled={typed !== "DELETE" || !pw || busy}>{busy ? "Deleting…" : "Delete my account permanently"}</button>
      </form>
    </section>
  );
}

export default function Settings() {
  const { user, setUser } = useAuth();
  const [sessions, setSessions] = useState(null);
  const [error, setError] = useState(null);
  const [saving, setSaving] = useState(false);
  const loadSessions = useCallback(() => { api.auth.sessions().then((d) => setSessions(d.items)).catch(() => setSessions([])); }, []);
  useEffect(loadSessions, [loadSessions]);
  if (!user) return <section className="container"><Spinner /></section>;
  const prefs = user.preferences;

  const update = async (patch) => {
    setSaving(true); setError(null);
    try {
      const next = await api.account.updatePreferences(patch);
      setUser({ ...user, preferences: next, profile: { ...user.profile, language: next.language } });
      if (patch.theme) { applyTheme(patch.theme); rememberTheme(patch.theme); }
    } catch (e) { setError(e); } finally { setSaving(false); }
  };
  const signOutOthers = async () => { try { await api.auth.logoutOthers(); loadSessions(); } catch (e) { setError(e); } };

  return (
    <section className="container narrow">
      <div className="page-head"><h1>Settings</h1><p className="muted">Appearance, privacy, sign-in details, password and your data.</p></div>
      <ErrorBanner error={error} />

      <section className="card" aria-labelledby="look-title">
        <h2 id="look-title">Appearance and language</h2>
        <fieldset className="seg seg--wide" aria-label="Theme">
          {[["system", "Match my device", "monitor"], ["light", "Light", "sun"], ["dark", "Dark", "moon"]].map(([k, l, ic]) => (
            <label key={k} className={prefs.theme === k ? "is-active" : ""}><input type="radio" name="theme" value={k} checked={prefs.theme === k} onChange={() => update({ theme: k })} disabled={saving} /><Icon name={ic} size={18} />{l}</label>
          ))}
        </fieldset>
        <label className="field"><span>Language</span>
          <select value={prefs.language} onChange={(e) => update({ language: e.target.value })} disabled={saving}>{LANGUAGES.map(([c, l]) => <option key={c} value={c}>{l}</option>)}</select>
          <small className="muted">Saved with your profile. The guidance text itself is currently available in English only.</small></label>
      </section>

      <section className="card" aria-labelledby="privacy-title">
        <h2 id="privacy-title">Privacy</h2>
        <Toggle checked={prefs.retain_images} onChange={(v) => update({ retain_images: v })} disabled={saving} label="Keep my photographs with my results"
          hint="Off by default. When on, a photograph you analyse can be kept (re-encoded, without camera metadata) in your private account storage, and you choose per analysis. Only you can see it; deleting the result deletes the photo." />
        <Toggle checked={prefs.notifications} onChange={(v) => update({ notifications: v })} disabled={saving} label="Notify me about account activity"
          hint="Stores your preference only. Plantify does not send marketing messages; this setting is for future security notices." />
      </section>

      <IdentityCard key={user.username + user.email} user={user} setUser={setUser} />
      <PasswordCard />

      <section className="card" aria-labelledby="sessions-title">
        <h2 id="sessions-title">Where you are signed in</h2>
        {!sessions ? <Spinner label="Loading sessions…" /> : (
          <ul className="sessionlist">{sessions.map((s, i) => <li key={i}><Icon name={/android|iphone|ipad|ios/i.test(s.device) ? "phone" : "settings"} size={18} /><span><strong>{s.current ? "This device" : "Another device"}</strong><small>{friendlyDevice(s.device)} · {s.persistent ? "remembered device" : "until the browser closes"} · last active {ago(s.last_seen_at)}</small></span></li>)}</ul>
        )}
        {sessions && sessions.length > 1 && <button className="btn btn--ghost" onClick={signOutOthers}>Sign out all other devices</button>}
        <p className="muted small">A normal sign-in ends when you close the browser, after 2 hours without use, or after 12 hours. “Remember me” lasts up to 30 days (7 days without use).</p>
      </section>

      <section className="card" aria-labelledby="data-title">
        <h2 id="data-title">Your data</h2>
        <p>Download everything Plantify stores about you (profile, results, conversations, activity) as a JSON file.</p>
        <a className="btn btn--ghost" href={api.account.exportUrl()} download><Icon name="download" size={18} />Download my data</a>
      </section>

      <DeleteCard />
    </section>
  );
}
