import { Suspense, lazy } from "react";
import { Link, Navigate, NavLink, Route, Routes, useLocation } from "react-router-dom";
import App from "./App.jsx";
import { useAuth } from "./auth/AuthContext.jsx";
import Footer from "./components/Footer.jsx";
import { Spinner } from "./components/widgets.jsx";
import About from "./pages/About.jsx";
import { Login, Recover, Register } from "./pages/Auth.jsx";
import Landing from "./pages/Landing.jsx";

const Compare = lazy(() => import("./pages/Compare.jsx"));

// Outer shell. Signed-out visitors see the public pages (landing, models, about) and the sign-in screens; everything else needs an account and is
// handed to <App/> (the signed-in workspace) only once the server says the session is valid. Every private API route is ALSO enforced by the backend.
function PublicLayout({ children }) {
  return (
    <div className="public">
      <header className="publicbar">
        <div className="container publicbar__inner">
          <Link to="/" className="brand publicbar__brand"><span className="brand__mark"><img src="/leaf.svg" alt="" width="22" height="22" /></span><span>Plantify</span></Link>
          <nav aria-label="Public" className="publicbar__links">
            <NavLink to="/compare">Models</NavLink>
            <NavLink to="/about">About</NavLink>
            <Link className="publicbar__signin" to="/login">Sign in</Link>
            <Link className="btn" to="/register">Get started</Link>
          </nav>
        </div>
      </header>
      <main className="main">{children}</main>
      <Footer />
    </div>
  );
}

export default function Root() {
  const { status } = useAuth();
  const location = useLocation();
  if (status === "loading") return <div className="splash" role="status"><span className="spinner__dot" /><span>Loading Plantify…</span></div>;
  const authed = status === "authed";
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route path="/register" element={<Register />} />
      <Route path="/recover" element={<Recover />} />
      {authed ? <Route path="*" element={<App />} /> : (
        <>
          <Route path="/" element={<PublicLayout><Landing /></PublicLayout>} />
          <Route path="/about" element={<PublicLayout><About /></PublicLayout>} />
          <Route path="/compare" element={<PublicLayout><Suspense fallback={<div className="container"><Spinner label="Loading charts…" /></div>}><Compare /></Suspense></PublicLayout>} />
          <Route path="*" element={<Navigate to="/login" replace state={{ from: location.pathname + location.search }} />} />
        </>
      )}
    </Routes>
  );
}
