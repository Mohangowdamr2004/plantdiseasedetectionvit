import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { AUTH_LOST_EVENT, api, setCsrfToken } from "../api/client.js";

// Account state for the whole app. The page never sees the session cookie (HttpOnly); it only knows whether GET /api/auth/me says the visitor is signed in.
// A component rendered WITHOUT this provider (e.g. in a unit test) gets the default below: not signed in, nothing loading.
const AuthContext = createContext({ status: "anon", user: null, session: null, notice: null, signIn: () => {}, signOut: async () => {}, refresh: async () => {}, setUser: () => {}, clearNotice: () => {} });
export const useAuth = () => useContext(AuthContext);

const THEME_KEY = "plantify:theme";

export function applyTheme(theme) {
  try {
    const root = document.documentElement;
    if (theme === "light" || theme === "dark") root.setAttribute("data-theme", theme);
    else root.removeAttribute("data-theme");               // "system": follow the operating system
  } catch { /* no document */ }
}
export function rememberTheme(theme) {
  try { localStorage.setItem(THEME_KEY, theme); } catch { /* storage blocked: the account setting still applies after sign-in */ }
}
export function restoreTheme() {
  try { applyTheme(localStorage.getItem(THEME_KEY) || "system"); } catch { /* ignore */ }
}

export function AuthProvider({ children }) {
  const [state, setState] = useState({ status: "loading", user: null, session: null, notice: null });

  const adopt = useCallback((d, notice = null) => {
    if (d && d.authenticated) {
      setCsrfToken(d.csrf_token);
      const theme = d.user && d.user.preferences ? d.user.preferences.theme : "system";
      applyTheme(theme);
      rememberTheme(theme);
      setState({ status: "authed", user: d.user, session: d.session || null, notice });
    } else {
      setCsrfToken(null);
      setState({ status: "anon", user: null, session: null, notice });
    }
  }, []);

  const refresh = useCallback(async () => {
    try { adopt(await api.auth.me()); } catch { setState((s) => (s.status === "loading" ? { status: "anon", user: null, session: null, notice: null } : s)); }
  }, [adopt]);

  useEffect(() => { restoreTheme(); refresh(); }, [refresh]);
  useEffect(() => {
    const lost = () => { setCsrfToken(null); setState((s) => (s.status === "authed" ? { status: "anon", user: null, session: null, notice: "Your session has ended. Please sign in again." } : s)); };
    const visible = () => { if (document.visibilityState === "visible") refresh(); };         // coming back to a tab: has the session expired meanwhile?
    window.addEventListener(AUTH_LOST_EVENT, lost);
    document.addEventListener("visibilitychange", visible);
    return () => { window.removeEventListener(AUTH_LOST_EVENT, lost); document.removeEventListener("visibilitychange", visible); };
  }, [refresh]);

  const value = useMemo(() => ({
    ...state,
    signIn: (d) => adopt({ ...d, authenticated: true }),
    signOut: async () => { try { await api.auth.logout(); } catch { /* the server session may already be gone */ } setCsrfToken(null); setState({ status: "anon", user: null, session: null, notice: null }); },
    refresh,
    setUser: (user) => setState((s) => ({ ...s, user })),
    clearNotice: () => setState((s) => ({ ...s, notice: null })),
  }), [state, adopt, refresh]);

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
