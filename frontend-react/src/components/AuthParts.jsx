import { cloneElement, useId, useState } from "react";
import { Link } from "react-router-dom";
import Icon from "./Icon.jsx";
import Botanical from "./Botanical.jsx";

// Layout shared by every sign-in screen: a calm brand panel beside the form (stacked on a phone).
export function AuthShell({ title, subtitle, children, footer }) {
  return (
    <div className="authshell">
      <aside className="authshell__brand" aria-hidden="false">
        <Link to="/" className="authshell__logo"><span className="brand__mark"><img src="/leaf.svg" alt="" width="22" height="22" /></span><span>Plantify</span></Link>
        <Botanical className="authshell__art" />
        <div className="authshell__copy">
          <h2>Spot plant disease early.<br />Know what to do next.</h2>
          <ul>
            <li><Icon name="check" size={18} />Two independently trained models, checked against reference photographs</li>
            <li><Icon name="check" size={18} />Says so when it is not sure, instead of guessing</li>
            <li><Icon name="check" size={18} />Your history stays private to your account</li>
          </ul>
        </div>
      </aside>
      <main className="authshell__panel">
        <div className="authcard">
          <h1>{title}</h1>
          {subtitle && <p className="muted authcard__sub">{subtitle}</p>}
          {children}
        </div>
        {footer && <p className="authshell__footer">{footer}</p>}
      </main>
    </div>
  );
}

export const PASSWORD_MIN = 10;
export const EMAIL_SHAPE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;
export const USERNAME_SHAPE = /^[A-Za-z0-9][A-Za-z0-9._-]{2,29}$/;

// A labelled text field with its own inline error (the server names the field in `error.details.field`). The label contains only its own name, so assistive
// technology announces "Username", and the hint / error are attached with aria-describedby.
export function Field({ label, error, hint, children }) {
  const id = useId();
  const note = error ? `${id}-err` : hint ? `${id}-hint` : undefined;
  return (
    <div className="field">
      <label htmlFor={id}><span>{label}</span></label>
      {cloneElement(children, { id, "aria-describedby": note })}
      {hint && !error && <small id={`${id}-hint`} className="muted">{hint}</small>}
      {error && <small id={`${id}-err`} className="field-error" role="alert">{error}</small>}
    </div>
  );
}

// Password input with a show / hide toggle. The value is never kept anywhere but in this component's parent state and is cleared on unmount with it.
export function PasswordField({ label, value, onChange, autoComplete, error, hint, required = true, autoFocus = false }) {
  const [shown, setShown] = useState(false);
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}><span>{label}</span></label>
      <div className="pwfield">
        <input id={id} type={shown ? "text" : "password"} value={value} onChange={(e) => onChange(e.target.value)} autoComplete={autoComplete} required={required} autoFocus={autoFocus}
          autoCapitalize="none" autoCorrect="off" spellCheck={false} maxLength={128} aria-invalid={error ? "true" : undefined} />
        <button type="button" className="pwfield__toggle" onClick={() => setShown((s) => !s)} aria-label={shown ? `Hide ${label.toLowerCase()}` : `Show ${label.toLowerCase()}`} aria-pressed={shown}>
          <Icon name={shown ? "eyeoff" : "eye"} size={18} />
        </button>
      </div>
      {hint && !error && <small className="muted">{hint}</small>}
      {error && <small className="field-error" role="alert">{error}</small>}
    </div>
  );
}

// Live length guidance under a NEW password field (the server applies the full policy, including the list of well-known passwords).
export function StrengthHint({ password }) {
  const n = password.length;
  const level = n === 0 ? 0 : n < PASSWORD_MIN ? 1 : n < 14 ? 2 : 3;
  const labels = ["", "Too short", "Acceptable", "Strong"];
  return (
    <div className="strength" aria-live="polite">
      <div className={`strength__bar strength__bar--${level}`} aria-hidden="true"><span /><span /><span /></div>
      <small className="muted">{n === 0 ? `At least ${PASSWORD_MIN} characters. A long phrase is better than a short complicated one.` : `${labels[level]} (${n} characters)${n < PASSWORD_MIN ? `; use at least ${PASSWORD_MIN}` : ""}`}</small>
    </div>
  );
}

// Map an API error that names a field onto that field; anything else stays a general message.
export function fieldErrors(error) {
  if (!error) return { general: null };
  const f = error.details && error.details.field;
  return f ? { [f]: error.message, general: null } : { general: error.message };
}
