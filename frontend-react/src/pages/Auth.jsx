import { useState } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { api } from "../api/client.js";
import { useAuth } from "../auth/AuthContext.jsx";
import { AuthShell, EMAIL_SHAPE, Field, PASSWORD_MIN, PasswordField, StrengthHint, USERNAME_SHAPE, fieldErrors } from "../components/AuthParts.jsx";
import Icon from "../components/Icon.jsx";
import { Spinner } from "../components/widgets.jsx";

// Only a plain in-app path may be returned to after sign-in (no scheme, no "//", no backslashes: React Router 6 has had open-redirect advisories for such inputs).
export const nextPath = (state) => (state && typeof state.from === "string" && /^\/(?!\/)[A-Za-z0-9\-._~\/?=&%#]*$/.test(state.from) ? state.from : "/");

// ------------------------------------------------------------------------------------------------ sign in
export function Login() {
  const { status, signIn, notice, clearNotice } = useAuth();
  const { state } = useLocation();
  const navigate = useNavigate();
  const [identifier, setIdentifier] = useState("");
  const [password, setPassword] = useState("");
  const [remember, setRemember] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  if (status === "authed") return <Navigate to={nextPath(state)} replace />;
  if (status === "loading") return <div className="container"><Spinner label="Checking your session…" /></div>;

  const ready = identifier.trim().length > 0 && password.length > 0;
  const submit = async (e) => {
    e.preventDefault();
    if (!ready || busy) return;
    setBusy(true); setError(null); clearNotice();
    try {
      const d = await api.auth.login({ identifier: identifier.trim(), password, remember });
      setPassword("");                                   // the typed password is dropped from memory as soon as the server has answered
      signIn(d);
      navigate(nextPath(state), { replace: true });
    } catch (err) { setError(err); setPassword(""); } finally { setBusy(false); }
  };

  return (
    <AuthShell title="Welcome back" subtitle="Sign in with your username or email and your password."
      footer={<>New to Plantify? <Link to="/register">Create an account</Link> · <Link to="/recover">Forgot your password?</Link></>}>
      {notice && <div className="banner banner--info" role="status"><p>{notice}</p></div>}
      <form onSubmit={submit} noValidate>
        <Field label="Username or email">
          <input value={identifier} onChange={(e) => setIdentifier(e.target.value)} autoComplete="username" autoCapitalize="none" autoCorrect="off" spellCheck={false} autoFocus required />
        </Field>
        <PasswordField label="Password" value={password} onChange={setPassword} autoComplete="current-password" />
        <label className="check remember">
          <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} />
          <span>Remember me on this device<small className="muted">Keeps you signed in for up to 30 days. Leave it off on a shared computer.</small></span>
        </label>
        {error && <p className="field-error" role="alert">{error.message}{error.code === "rate_limited" && error.details && error.details.retry_after ? ` Try again in about ${Math.ceil(error.details.retry_after / 60)} min.` : ""}</p>}
        <button className="btn btn--lg btn--block" type="submit" disabled={!ready || busy}>{busy ? "Signing in…" : "Sign in"}</button>
      </form>
    </AuthShell>
  );
}

// ------------------------------------------------------------------------------------------------ create an account
export function Register() {
  const { status, signIn } = useAuth();
  const navigate = useNavigate();
  const [f, setF] = useState({ fullName: "", username: "", email: "", password: "", confirmPassword: "" });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  if (status === "authed") return <Navigate to="/" replace />;
  if (status === "loading") return <div className="container"><Spinner label="Checking your session…" /></div>;

  const set = (k) => (v) => setF((x) => ({ ...x, [k]: typeof v === "string" ? v : v.target.value }));
  const problems = {
    username: f.username && !USERNAME_SHAPE.test(f.username.trim()) ? "3-30 characters: letters, digits, dots, hyphens or underscores." : null,
    email: f.email && !EMAIL_SHAPE.test(f.email.trim()) ? "Enter a valid email address." : null,
    confirm_password: f.confirmPassword && f.confirmPassword !== f.password ? "The two passwords do not match." : null,
  };
  const ready = f.fullName.trim() && USERNAME_SHAPE.test(f.username.trim()) && EMAIL_SHAPE.test(f.email.trim()) && f.password.length >= PASSWORD_MIN && f.confirmPassword === f.password;
  const server = fieldErrors(error);
  const submit = async (e) => {
    e.preventDefault();
    if (!ready || busy) return;
    setBusy(true); setError(null);
    try {
      const d = await api.auth.register({ fullName: f.fullName.trim(), username: f.username.trim(), email: f.email.trim(), password: f.password, confirmPassword: f.confirmPassword });
      setF((x) => ({ ...x, password: "", confirmPassword: "" }));
      signIn(d);
      navigate("/", { replace: true });
    } catch (err) { setError(err); } finally { setBusy(false); }
  };

  return (
    <AuthShell title="Create your account" subtitle="Free, and ready straight away: your account works as soon as you create it."
      footer={<>Already have an account? <Link to="/login">Sign in</Link></>}>
      <form onSubmit={submit} noValidate>
        <Field label="Full name" error={server.full_name}>
          <input value={f.fullName} onChange={set("fullName")} autoComplete="name" maxLength={100} autoFocus required />
        </Field>
        <div className="formgrid">
          <Field label="Username" error={problems.username || server.username} hint="Your public sign-in name. You can change it later.">
            <input value={f.username} onChange={set("username")} autoComplete="username" autoCapitalize="none" autoCorrect="off" spellCheck={false} maxLength={30} required aria-invalid={problems.username || server.username ? "true" : undefined} />
          </Field>
          <Field label="Email address" error={problems.email || server.email} hint="For your account details only. Plantify does not send you email.">
            <input type="email" value={f.email} onChange={set("email")} autoComplete="email" inputMode="email" required aria-invalid={problems.email || server.email ? "true" : undefined} />
          </Field>
        </div>
        <PasswordField label="Password" value={f.password} onChange={set("password")} autoComplete="new-password" error={server.password} />
        <StrengthHint password={f.password} />
        <PasswordField label="Confirm password" value={f.confirmPassword} onChange={set("confirmPassword")} autoComplete="new-password" error={problems.confirm_password || server.confirm_password} />
        {server.general && <p className="field-error" role="alert">{server.general}</p>}
        <button className="btn btn--lg btn--block" type="submit" disabled={!ready || busy}>{busy ? "Creating your account…" : "Create account"}</button>
        <p className="muted small authcard__note"><Icon name="lock" size={14} /><span>By creating an account you accept the <Link to="/about#privacy" target="_blank">privacy notice</Link>: Plantify stores your account details and analysis history, never your photographs unless you opt in. Your password is stored only as a salted Argon2id hash.</span></p>
      </form>
    </AuthShell>
  );
}

// ------------------------------------------------------------------------------------------------ forgotten password: an honest explanation (there is no e-mail or code recovery)
export function Recover() {
  return (
    <AuthShell title="Forgot your password?" subtitle="Plantify cannot reset it for you automatically."
      footer={<><Link to="/login">Back to sign in</Link></>}>
      <div className="stack">
        <div className="callout"><strong>Ask the administrator</strong><p>Plantify has no email or messaging system, so there is no automatic reset link. Contact the person who runs this Plantify installation and tell them your username. After checking that it is really you, they set a new password for your account. It signs you out everywhere, and you can then change the password yourself in <em>Settings</em>.</p></div>
        <div className="callout callout--muted"><strong>If you run this installation</strong><p>From the project folder: <code>python -m backend.auth.cli set-password --username &lt;name&gt;</code> (the new password is typed hidden, twice).</p></div>
        <div className="callout callout--muted"><strong>Remember your password next time</strong><p>While you are signed in you can change it at any time (<em>Settings → Change password</em>); a password manager makes a long passphrase easy to keep.</p>
          <Link className="btn btn--ghost" to="/login">Try signing in again</Link></div>
      </div>
    </AuthShell>
  );
}
