import { Suspense, lazy } from "react";
import { Link, Route, Routes } from "react-router-dom";
import Navbar from "./components/Navbar.jsx";
import Footer from "./components/Footer.jsx";
import Home from "./pages/Home.jsx";
import Detect from "./pages/Detect.jsx";
import Results from "./pages/Results.jsx";
import Analysis from "./pages/Analysis.jsx";
import Analytics from "./pages/Analytics.jsx";
import Assistant from "./pages/Assistant.jsx";
import History from "./pages/History.jsx";
import About from "./pages/About.jsx";
import Admin from "./pages/Admin.jsx";
import Profile from "./pages/Profile.jsx";
import Settings from "./pages/Settings.jsx";
import { HistoryDetail } from "./pages/MyHistory.jsx";
import { Spinner } from "./components/widgets.jsx";

// recharts is large; load it only when the comparison page is opened
const Compare = lazy(() => import("./pages/Compare.jsx"));

export default function App() {
  return (
    <div className="app">
      <Navbar />
      <div className="app__body">
      <main className="main">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/detect" element={<Detect initialSource="upload" />} />
          <Route path="/capture" element={<Detect initialSource="camera" />} />
          <Route path="/results" element={<Results />} />
          <Route path="/analysis" element={<Analysis />} />
          <Route path="/compare" element={<Suspense fallback={<div className="container"><Spinner label="Loading charts…" /></div>}><Compare /></Suspense>} />
          <Route path="/assistant" element={<Assistant />} />
          <Route path="/history" element={<History />} />
          <Route path="/history/:id" element={<HistoryDetail />} />
          <Route path="/analytics" element={<Analytics />} />
          <Route path="/profile" element={<Profile />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="/admin" element={<Admin />} />
          <Route path="/about" element={<About />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>
      <Footer />
      </div>
    </div>
  );
}

function NotFound() {
  return (
    <section className="container narrow">
      <div className="empty">
        <h1>Page not found</h1>
        <p>The page you asked for does not exist.</p>
        <Link className="btn" to="/">Back to the dashboard</Link>
      </div>
    </section>
  );
}
