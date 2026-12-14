import { useCallback, useEffect, useRef, useState } from "react";

// Live camera capture. Ported from the working approach of the legacy capture page (rear-camera hint, canvas -> JPEG blob,
// stop the tracks) and extended with what it lacked: explicit permission / unsupported-device / camera-error states,
// retake, and guaranteed release of the camera when the user leaves.
//
// status: idle | requesting | live | captured | denied | unsupported | insecure | not_found | in_use | error
const MESSAGES = {
  denied: "Camera permission was denied. Allow camera access for this site in your browser's address-bar or site settings, then press “Start camera” again — or upload a photo instead.",
  unsupported: "This browser or device does not support camera access. Upload a photo from your device instead.",
  insecure: "Browsers only allow camera access on HTTPS pages or on localhost. Open the app via http://localhost, or upload a photo (on a phone you can also use the camera app below).",
  not_found: "No camera was found on this device. Upload a photo instead.",
  in_use: "The camera could not be started — it may be in use by another application. Close the other application and try again, or upload a photo.",
  error: "The camera could not be started. Try again, or upload a photo instead.",
};
const MAX_SIDE = 1600; // captured frames are downscaled so the upload stays small

export function classifyCameraError(err) {
  const name = err && err.name;
  if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") return "denied";
  if (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "OverconstrainedError") return "not_found";
  if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") return "in_use";
  return "error";
}

export function cameraSupport() {
  if (typeof navigator === "undefined" || !navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") return "unsupported";
  if (typeof window !== "undefined" && window.isSecureContext === false) return "insecure";
  return "ok";
}

export default function CameraCapture({ onCapture, onClear, onUseUpload }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const phoneInputRef = useRef(null);
  const [status, setStatus] = useState(() => {
    const s = cameraSupport();
    return s === "ok" ? "idle" : s;
  });
  const [shot, setShot] = useState(null); // object URL of the captured frame

  const stopStream = useCallback(() => {
    const s = streamRef.current;
    if (s) s.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }, []);

  // Release the camera whenever the user leaves (route change, switching to the upload tab, closing/hiding the page).
  useEffect(() => {
    const release = () => stopStream();
    window.addEventListener("pagehide", release);
    return () => {
      window.removeEventListener("pagehide", release);
      stopStream();
    };
  }, [stopStream]);
  useEffect(() => () => shot && URL.revokeObjectURL(shot), [shot]);

  const start = async () => {
    const support = cameraSupport();
    if (support !== "ok") return setStatus(support);
    stopStream();
    setStatus("requesting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 960 } }, audio: false,
      });
      streamRef.current = stream;
      setStatus("live");
      // the <video> element exists only in the "live" render; attach the stream once it is mounted
      requestAnimationFrame(() => {
        const v = videoRef.current;
        if (v && streamRef.current === stream) {
          v.srcObject = stream;
          const p = v.play && v.play();
          if (p && p.catch) p.catch(() => {});
        }
      });
    } catch (err) {
      stopStream();
      setStatus(classifyCameraError(err));
    }
  };

  const capture = () => {
    const v = videoRef.current;
    if (!v || !v.videoWidth || !v.videoHeight) return setStatus("error");
    const scale = Math.min(1, MAX_SIDE / Math.max(v.videoWidth, v.videoHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(v.videoWidth * scale);
    canvas.height = Math.round(v.videoHeight * scale);
    const ctx = canvas.getContext("2d");
    if (!ctx) return setStatus("error");
    ctx.drawImage(v, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) return setStatus("error");
      const file = new File([blob], "camera-capture.jpg", { type: "image/jpeg" });
      stopStream(); // the camera is released as soon as the photo is taken
      setShot(URL.createObjectURL(blob));
      setStatus("captured");
      onCapture(file);
    }, "image/jpeg", 0.92);
  };

  const retake = () => {
    setShot(null);
    if (onClear) onClear();
    start();
  };

  const failed = MESSAGES[status];
  return (
    <div className="camera" data-status={status}>
      {status === "idle" && (
        <div className="camera__stage camera__stage--idle">
          <p>Take a sharp, well-lit photo of one leaf. Your browser will ask for permission to use the camera.</p>
          <button type="button" className="btn" onClick={start}>Start camera</button>
        </div>
      )}
      {status === "requesting" && <div className="camera__stage" role="status">Waiting for camera permission…</div>}
      {status === "live" && (
        <div className="camera__stage">
          <video ref={videoRef} className="camera__video" autoPlay playsInline muted aria-label="Live camera preview" />
          <div className="camera__actions">
            <button type="button" className="btn" onClick={capture}>Capture photo</button>
            <button type="button" className="btn btn--ghost" onClick={() => { stopStream(); setStatus("idle"); }}>Stop camera</button>
          </div>
        </div>
      )}
      {status === "captured" && (
        <div className="camera__stage">
          <img className="camera__shot" src={shot} alt="Captured leaf photo" />
          <div className="camera__actions">
            <button type="button" className="btn btn--ghost" onClick={retake}>Retake photo</button>
          </div>
        </div>
      )}
      {failed && (
        <div className="banner banner--warn" role="alert">
          <strong>Camera unavailable</strong>
          <p>{failed}</p>
          <div className="camera__actions">
            {(status === "denied" || status === "in_use" || status === "error") && (
              <button type="button" className="btn btn--ghost" onClick={start}>Try again</button>
            )}
            {onUseUpload && <button type="button" className="btn" onClick={onUseUpload}>Upload a photo instead</button>}
            <button type="button" className="btn btn--ghost" onClick={() => phoneInputRef.current && phoneInputRef.current.click()}>
              Use the phone camera app
            </button>
            <input ref={phoneInputRef} type="file" accept="image/*" capture="environment" hidden aria-label="Photo from the device camera app"
              onChange={(e) => { const f = e.target.files && e.target.files[0]; if (f) onCapture(f, { fromDevice: true }); }} />
          </div>
        </div>
      )}
    </div>
  );
}
