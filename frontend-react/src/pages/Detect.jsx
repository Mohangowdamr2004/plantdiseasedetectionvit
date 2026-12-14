import { useCallback, useEffect, useRef, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../auth/AuthContext.jsx";
import { api } from "../api/client.js";
import CameraCapture from "../components/CameraCapture.jsx";
import { ErrorBanner, Spinner } from "../components/widgets.jsx";
import { PredictionProgress, QualityAdvicePanel } from "../components/QualityPanel.jsx";

const MAX_MB = 8;
const ACCEPT = ["image/jpeg", "image/png", "image/webp"];

// Small JPEG thumbnail of the user's photo, kept in sessionStorage so the comparison still shows it after a page reload.
// Purely cosmetic: failure (no canvas, storage blocked, huge image) is ignored.
async function storeThumbnail(file) {
  try {
    const url = URL.createObjectURL(file);
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = reject;
      el.src = url;
    });
    const scale = Math.min(1, 384 / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
    canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
    URL.revokeObjectURL(url);
    sessionStorage.setItem("plantify:last:photo", JSON.stringify(canvas.toDataURL("image/jpeg", 0.85)));
  } catch {
    try { sessionStorage.removeItem("plantify:last:photo"); } catch { /* ignore */ }
  }
}

export default function Detect({ initialSource = "upload" }) {
  const navigate = useNavigate();
  const { pathname, state: navState } = useLocation();
  const { user } = useAuth();
  const [retain, setRetain] = useState(false);          // keep THIS photograph with the saved result (offered only when the account setting allows it)
  const inputRef = useRef(null);
  // the URL decides the source (/capture = camera), so the navbar links and the tabs can never disagree
  const source = pathname === "/capture" ? "camera" : pathname === "/detect" ? "upload" : initialSource; // "upload" | "camera"
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [quality, setQuality] = useState(null);       // pre-prediction photo advice (never blocks the submit)
  const [models, setModels] = useState(null);
  const [model, setModel] = useState("vit_rw_v3");
  const [showAll, setShowAll] = useState(false);   // preserved checkpoints (laboratory v1 / v2 / legacy / archived CNN) are hidden unless asked for
  const [explain, setExplain] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [fileError, setFileError] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  // "single" = one-model prediction; "evidence" = the two main models (ViT-B/16 + MobileNetV2) + similar reference photographs + knowledge-base evidence + verification.
  // The evidence option is offered only when the backend reports the image-aware analysis as available.
  const [mode, setModeState] = useState("single");
  const modeTouched = useRef(false);
  const setMode = (m) => { modeTouched.current = true; setModeState(m); };
  const [analysisAvailable, setAnalysisAvailable] = useState(false);

  const loadModels = useCallback(() => {
    api.models(showAll).then((d) => {
      setModels(d.models);
      const firstReady = d.models.find((m) => m.key === d.default && m.available) || d.models.find((m) => m.available);
      if (firstReady) setModel(firstReady.key);
    }).catch(setError);
  }, [showAll]);
  useEffect(loadModels, [loadModels]);
  useEffect(() => {
    api.health().then((h) => {
      const available = Boolean(h && h.image_aware_analysis && h.image_aware_analysis.available);
      setAnalysisAvailable(available);
      if (available && !modeTouched.current) setModeState("evidence");      // V7: the full two-model, evidence-checked analysis is the default; "Single model" stays one click away (a choice made before the health check returns is kept)
    }).catch(() => setAnalysisAvailable(false));
  }, []);
  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);

  const clear = () => { setFile(null); setPreview(null); setQuality(null); };
  useEffect(() => { clear(); setFileError(null); }, [source]);
  useEffect(() => { if (navState && navState.file) choose(navState.file); }, []); // eslint-disable-line react-hooks/exhaustive-deps -- runs after the clear() effect above, also when React StrictMode re-runs effects in development; a photograph handed over from the dashboard quick action

  const choose = (f) => {
    setError(null);
    setFileError(null);
    if (!f) return;
    if (!ACCEPT.includes(f.type)) return setFileError("Please choose a JPG, PNG or WEBP image.");
    if (f.size > MAX_MB * 1024 * 1024) return setFileError(`That file is larger than ${MAX_MB} MB.`);
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setQuality(null);
    api.imageQuality(f).then(setQuality).catch(() => setQuality(null));    // advisory only: a failure here must never stop the analysis
  };

  const switchSource = (next) => {
    if (next === source) return;
    navigate(next === "camera" ? "/capture" : "/detect", { replace: true });
  };

  const submit = async (e) => {
    e.preventDefault();
    if (busy) return;                                    // a second submit while one is running would start a duplicate analysis
    if (!file) return setFileError(source === "camera" ? "Capture a photo first." : "Choose an image first.");
    setBusy(true);
    setError(null);
    try {
      if (mode === "evidence" && analysisAvailable) {
        const analysis = await api.analyze(file, { explain, retainImage: retain });
        try { sessionStorage.setItem("plantify:analysis", JSON.stringify(analysis)); } catch { /* storage unavailable: result still passes via router state */ }
        storeThumbnail(file);
        navigate("/analysis", { state: { result: analysis, preview, file } });
        return;
      }
      const result = await api.predict(file, model, { explain, retainImage: retain });
      try {
        sessionStorage.setItem("plantify:last", JSON.stringify(result));
      } catch { /* storage unavailable: result still passes via router state */ }
      storeThumbnail(file); // not awaited: only needed to keep the comparison photo after a reload
      navigate("/results", { state: { result, preview } });
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  const selected = models && models.find((m) => m.key === model);
  const evidenceMode = mode === "evidence" && analysisAvailable;
  const sizeLabel = file ? (file.size >= 1048576 ? `${(file.size / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(file.size / 1024))} KB`) : "";

  return (
    <section className="container narrow">
      <div className="page-head">
        <h1>{source === "camera" ? "Capture a leaf photo" : "Disease detection"}</h1>
        <p className="muted">Use a sharp, well-lit photo of one leaf. Plantify knows 14 crops and 36 crop / condition classes; other plants cannot be diagnosed.</p>
      </div>

      <div className="tabs" role="tablist" aria-label="Photo source">
        <button type="button" role="tab" aria-selected={source === "upload"} className={`tab ${source === "upload" ? "is-active" : ""}`} onClick={() => switchSource("upload")}>
          Upload a photo
        </button>
        <button type="button" role="tab" aria-selected={source === "camera"} className={`tab ${source === "camera" ? "is-active" : ""}`} onClick={() => switchSource("camera")}>
          Use the camera
        </button>
      </div>

      <form onSubmit={submit} className="stack">
        {source === "upload" ? (
          <div>
            <div
              className={`dropzone ${preview ? "has-preview" : ""} ${dragOver ? "is-over" : ""}`}
              onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => { e.preventDefault(); setDragOver(false); choose(e.dataTransfer.files[0]); }}
              onClick={() => inputRef.current && inputRef.current.click()}
              role="button" tabIndex={0}
              onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); inputRef.current.click(); } }}
            >
              {preview ? <img src={preview} alt="Selected leaf preview" /> : (
                <div>
                  <span className="dropzone__icon" aria-hidden="true">
                    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M12 16V5M7.5 9.5 12 5l4.5 4.5M5 19h14" /></svg>
                  </span>
                  <p><strong>Click to choose</strong> or drag a leaf photo here</p>
                  <p className="muted small">JPG, PNG or WEBP · up to {MAX_MB} MB</p>
                </div>
              )}
              <input ref={inputRef} type="file" accept={ACCEPT.join(",")} hidden aria-label="Leaf image"
                onChange={(e) => choose(e.target.files[0])} />
            </div>
            {file && (
              <div className="preview-actions">
                <span className="muted small">{file.name} · {sizeLabel}</span>
                <button type="button" className="btn btn--ghost" onClick={() => { clear(); setFileError(null); if (inputRef.current) inputRef.current.value = ""; }}>Remove image</button>
              </div>
            )}
          </div>
        ) : (
          <>
            <CameraCapture onCapture={choose} onClear={clear} onUseUpload={() => switchSource("upload")} />
            {file && preview && file.name !== "camera-capture.jpg" && <img className="photo photo--small" src={preview} alt="Selected leaf preview" />}
          </>
        )}
        {fileError && <p className="field-error" role="alert">{fileError}</p>}
        {!file && <p className="muted small">For the most reliable result: one leaf filling most of the frame, in focus, in daylight, on a plain or uncluttered background.</p>}

        {analysisAvailable && (
          <fieldset className="models" aria-label="Analysis mode">
            <legend>Analysis</legend>
            <label className="model-option">
              <input type="radio" name="mode" value="evidence" checked={mode === "evidence"} onChange={() => setMode("evidence")} />
              <span><strong>Evidence-checked analysis</strong><span className="badge badge--ok">ViT-B/16 + MobileNetV2</span>
                <small>Runs both models, compares them, checks the result against similar reference photographs and the knowledge base, and
                  confirms a diagnosis only when the evidence agrees. Works fully offline.</small></span>
            </label>
            <label className="model-option">
              <input type="radio" name="mode" value="single" checked={mode === "single"} onChange={() => setMode("single")} />
              <span><strong>Single model</strong><small>One model plus the image checks. Faster; no fusion and no evidence check.</small></span>
            </label>
          </fieldset>
        )}

        {mode === "single" || !analysisAvailable ? (
        <fieldset className="models">
          <legend>Model</legend>
          <label className="check">
            <input type="checkbox" name="show-preserved" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} />
            <span>Show preserved models<small className="muted"> — laboratory v1 / v2, the legacy reference and the archived small CNN (not part of the main workflow).</small></span>
          </label>
          {!models && !error && <Spinner label="Loading models…" />}
          {models && models.map((m) => (
            <label key={m.key} className={`model-option ${!m.available ? "is-disabled" : ""}`}>
              <input type="radio" name="model" value={m.key} checked={model === m.key} disabled={!m.available}
                onChange={() => setModel(m.key)} />
              <span>
                <strong>{m.label}</strong>
                {(m.workflow_role === "primary" || m.role === "primary") && <span className="badge badge--ok">primary</span>}
                {m.workflow_role === "secondary" && <span className="badge badge--muted">secondary</span>}
                {m.role === "reference" && <span className="badge badge--muted">reference</span>}
                <small>{m.available ? m.description : "Not trained yet — unavailable"}</small>
              </span>
            </label>
          ))}
        </fieldset>
        ) : null}

        {evidenceMode ? (
          <label className="check">
            <input type="checkbox" checked={explain} onChange={(e) => setExplain(e.target.checked)} />
            <span>Show where the primary model looked (heatmap)<small className="muted"> — attention rollout; not a lesion detector.</small></span>
          </label>
        ) : selected && (
          <label className="check">
            <input type="checkbox" checked={explain} onChange={(e) => setExplain(e.target.checked)} />
            <span>
              Show where the model looked (heatmap)
              <small className="muted"> — {selected.kind === "vit"
                ? "attention rollout, available only for the ViT models"
                : "Grad-CAM for this convolutional model; attention rollout exists only for the ViT"}. Not a lesion detector.</small>
            </span>
          </label>
        )}

        {user && user.preferences.retain_images && (
          <label className="check">
            <input type="checkbox" checked={retain} onChange={(e) => setRetain(e.target.checked)} />
            <span>Keep this photograph with the saved result<small className="muted"> — stored privately in your account (you turned this option on in Settings). Leave it off to save the result only.</small></span>
          </label>
        )}
        {user && !user.preferences.retain_images && <p className="muted small">The result will be saved to your history. The photograph itself is not kept (you can change this in Settings).</p>}
        {error && error.details && error.details.state === "VALIDATION_ERROR" ? (
          <div className="banner banner--error" role="alert">
            <strong>Image could not be read</strong>
            <p>{error.message}</p>
            <p>Please submit a clear photograph of a single leaf from a supported crop (JPG, PNG or WEBP).</p>
          </div>
        ) : <ErrorBanner error={error} onRetry={error && error.code === "network" ? loadModels : undefined} />}
        {file && !busy && <QualityAdvicePanel advice={quality} title="Photo check before you analyse" />}
        <button className="btn btn--lg" type="submit" disabled={busy || !file || (!evidenceMode && (!selected || !selected.available))}>
          {busy ? "Analysing…" : evidenceMode ? "Analyse with evidence check" : "Analyse leaf"}
        </button>
        <PredictionProgress active={busy} mode={evidenceMode ? "evidence" : "single"} />
      </form>
    </section>
  );
}
