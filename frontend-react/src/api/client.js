// Thin client for the Plantify REST API. Every function returns real server data or throws ApiError;
// there is no mock mode and no fallback data.
const BASE = (import.meta.env && import.meta.env.VITE_API_BASE) || "";

export class ApiError extends Error {
  constructor(message, { code = "error", status = 0, details = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

const CLIENT_KEY = "plantify:clientId";

export function getClientId() {
  try {
    let id = localStorage.getItem(CLIENT_KEY);
    if (!id) {
      id = (crypto.randomUUID ? crypto.randomUUID() : `c${Date.now()}${Math.random().toString(36).slice(2)}`).replace(/[^A-Za-z0-9_-]/g, "");
      localStorage.setItem(CLIENT_KEY, id);
    }
    return id;
  } catch {
    return "anonymous-session"; // storage blocked: history simply will not persist across reloads
  }
}

// Session handling (accounts): the session itself is an HttpOnly cookie the page cannot read. The page only keeps the CSRF token that GET /api/auth/me hands out,
// and sends it on every state-changing request.
let csrfToken = null;
export const setCsrfToken = (t) => { csrfToken = t || null; };
export const AUTH_LOST_EVENT = "plantify:auth-lost";

async function request(path, { method = "GET", body, headers = {}, json } = {}) {
  const init = { method, credentials: "include", headers: { "X-Client-Id": getClientId(), ...headers } };
  if (csrfToken && method !== "GET" && method !== "HEAD") init.headers["X-CSRF-Token"] = csrfToken;
  if (json !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(json);
  } else if (body) {
    init.body = body;
  }
  let res;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError(
      "Cannot reach the Plantify backend. Make sure it is running (python -m backend.app) and try again.",
      { code: "network" },
    );
  }
  let payload = null;
  try {
    payload = await res.json();
  } catch {
    /* non-JSON response */
  }
  if (!res.ok || !payload || payload.success === false) {
    const err = payload && payload.error;
    if (res.status === 401 && err && err.code === "not_authenticated" && typeof window !== "undefined") window.dispatchEvent(new Event(AUTH_LOST_EVENT));   // the session ended (expired / revoked)
    throw new ApiError(err ? err.message : `Server returned HTTP ${res.status}.`, {
      code: err ? err.code : "http_error",
      status: res.status,
      details: err ? err.details : null,
    });
  }
  return payload.data;
}

export const api = {
  health: () => request("/api/health"),
  models: (all = false) => request(all ? "/api/models?all=1" : "/api/models"),   // default: the two main-workflow models; all=true also lists the preserved checkpoints
  performance: () => request("/api/model/performance"),
  diseaseInfo: (label) => request(`/api/disease-info?label=${encodeURIComponent(label)}`),   // the external information page for one supported class (additive)
  coverage: () => request("/api/coverage"),                       // crops and conditions documented in the knowledge base (read-only, additive endpoint)
  healthyReferences: () => request("/api/reference/healthy"),       // one verified healthy reference photograph per crop
  assetUrl: (path) => `${BASE}${path}`,
  confusionMatrixData: (evalName) => request(`/api/model/confusion-matrix-data/${encodeURIComponent(evalName)}`),   // the stored laboratory-split matrix as data (read-only)
  confusionMatrixUrl: (evalName) => `${BASE}/api/model/confusion-matrix/${encodeURIComponent(evalName)}`,
  predict: (file, model, { explain = false, retainImage = false } = {}) => {
    const form = new FormData();
    form.append("image", file);
    if (model) form.append("model", model);
    if (explain) form.append("explain", "true");
    if (retainImage) form.append("retain_image", "true");
    return request("/api/disease/predict", { method: "POST", body: form });
  },
  // image-aware, evidence-checked analysis: three trained models + visual references + knowledge-base evidence + verification
  analyze: (file, { explain = false, retainImage = false } = {}) => {
    const form = new FormData();
    form.append("image", file);
    if (explain) form.append("explain", "true");
    if (retainImage) form.append("retain_image", "true");
    return request("/api/disease/analyze", { method: "POST", body: form });
  },
  // fast pre-prediction photo check (no model): what is wrong with the photograph and how to improve it
  imageQuality: (file) => {
    const form = new FormData();
    form.append("image", file);
    return request("/api/image/quality", { method: "POST", body: form });
  },
  externalEvaluation: () => request("/api/model/external-evaluation"),
  currentEvaluation: () => request("/api/model/current-evaluation"),   // development-set figures of the SERVED rule (read-only, additive endpoint)
  submitFeedback: ({ analysisId, claimedLabel, note, consent, file }) => {
    const form = new FormData();
    form.append("analysis_id", analysisId);
    form.append("claimed_label", claimedLabel);
    if (note) form.append("note", note);
    if (consent && file) {
      form.append("consent_store_image", "true");
      form.append("image", file);
    }
    return request("/api/feedback", { method: "POST", body: form });
  },
  ask: (question, contextLabel) =>
    request("/api/chatbot/ask", { method: "POST", json: { question, ...(contextLabel ? { context_label: contextLabel } : {}) } }),
  suggestions: () => request("/api/chatbot/suggestions"),
  chatbotStatus: () => request("/api/chatbot/status"),          // whether the optional AI layer is on (provider / model names only; the key exists only on the server)
  history: (limit = 100) => request(`/api/history?limit=${limit}`),
  clearHistory: () => request("/api/history", { method: "DELETE" }),

  // ------------------------------------------------------------------ accounts (username / email + password; the server stores only an Argon2id hash)
  auth: {
    register: ({ fullName, username, email, password, confirmPassword, remember }) => request("/api/auth/register", { method: "POST",
      json: { full_name: fullName, username, email, password, confirm_password: confirmPassword, ...(remember ? { remember: true } : {}) } }),
    login: ({ identifier, password, remember }) => request("/api/auth/login", { method: "POST", json: { identifier, password, remember: Boolean(remember) } }),
    me: () => request("/api/auth/me"),
    logout: () => request("/api/auth/logout", { method: "POST" }),
    logoutOthers: () => request("/api/auth/logout-all", { method: "POST" }),
    sessions: () => request("/api/auth/sessions"),
  },
  account: {
    options: () => request("/api/account/options"),
    updateProfile: (body) => request("/api/account/profile", { method: "PATCH", json: body }),
    updatePreferences: (body) => request("/api/account/preferences", { method: "PATCH", json: body }),
    uploadPhoto: (file) => { const f = new FormData(); f.append("photo", file); return request("/api/account/photo", { method: "PUT", body: f }); },
    removePhoto: () => request("/api/account/photo", { method: "DELETE" }),
    photoUrl: (version) => `${BASE}/api/account/photo?v=${version || 0}`,
    // changing the username / email address / password, and deleting the account, all re-check the CURRENT password on the server
    updateIdentity: ({ username, email, currentPassword }) => request("/api/account/identity", { method: "PATCH", json: { ...(username !== undefined ? { username } : {}), ...(email !== undefined ? { email } : {}), current_password: currentPassword } }),
    changePassword: ({ currentPassword, newPassword, confirmPassword }) => request("/api/account/password", { method: "POST", json: { current_password: currentPassword, new_password: newPassword, confirm_password: confirmPassword } }),
    deleteAccount: ({ password }) => request("/api/account/delete", { method: "POST", json: { password, confirm: "DELETE" } }),
    exportUrl: () => `${BASE}/api/account/export`,
  },
  me: {
    dashboard: () => request("/api/me/dashboard"),
    predictions: (params = {}) => request(`/api/me/predictions?${new URLSearchParams(Object.entries(params).filter(([, v]) => v !== "" && v != null))}`),
    prediction: (id) => request(`/api/me/predictions/${encodeURIComponent(id)}`),
    predictionImageUrl: (id) => `${BASE}/api/me/predictions/${encodeURIComponent(id)}/image`,
    report: (id) => request(`/api/me/predictions/${encodeURIComponent(id)}/report`),   // the individual graphical report of one saved detection
    analytics: (params = {}) => request(`/api/me/analytics?${new URLSearchParams(Object.entries(params).filter(([, v]) => v !== "" && v != null))}`),
    deletePrediction: (id) => request(`/api/me/predictions/${encodeURIComponent(id)}`, { method: "DELETE" }),
    clearPredictions: () => request("/api/me/predictions", { method: "DELETE" }),
    conversations: (q) => request(`/api/me/conversations${q ? `?q=${encodeURIComponent(q)}` : ""}`),
    createConversation: (body = {}) => request("/api/me/conversations", { method: "POST", json: body }),
    conversation: (id) => request(`/api/me/conversations/${encodeURIComponent(id)}`),
    renameConversation: (id, title) => request(`/api/me/conversations/${encodeURIComponent(id)}`, { method: "PATCH", json: { title } }),
    deleteConversation: (id) => request(`/api/me/conversations/${encodeURIComponent(id)}`, { method: "DELETE" }),
    // imageIds: photographs held for this chat (api.ai.uploadChatImage); reportPredictionId: ask about the saved AI visual assessment of one of the user's detections
    ask: (id, question, contextLabel, { imageIds = [], reportPredictionId = null } = {}) => request(`/api/me/conversations/${encodeURIComponent(id)}/messages`, { method: "POST",
      json: { question, ...(contextLabel ? { context_label: contextLabel } : {}), ...(imageIds.length ? { image_ids: imageIds } : {}), ...(reportPredictionId ? { report_prediction_id: reportPredictionId } : {}) } }),
    activity: (limit = 30) => request(`/api/me/activity?limit=${limit}`),
  },
  // ------------------------------------------------------------------ the optional AI layers (each is a separate switch on the server; the API key never reaches the browser)
  ai: {
    status: () => request("/api/ai/status"),
    giveConsent: (version) => request("/api/ai/consent", { method: "POST", json: { accept: true, version } }),
    withdrawConsent: () => request("/api/ai/consent", { method: "DELETE" }),
    // the AI visual assessment of one photograph, shown NEXT TO (never merged into) the stored ML result of the detection `predictionId`
    analyzePhoto: (file, predictionId, { useMlContext = true } = {}) => {
      const form = new FormData();
      form.append("image", file);
      if (predictionId) form.append("prediction_id", predictionId);
      if (!useMlContext) form.append("use_ml_context", "false");
      return request("/api/ai/vision/analyze", { method: "POST", body: form });
    },
    savedReport: (predictionId) => request(`/api/ai/vision/report/${encodeURIComponent(predictionId)}`),
    uploadChatImage: (file) => { const form = new FormData(); form.append("image", file); return request("/api/ai/chat-images", { method: "POST", body: form }); },
    deleteChatImage: (id) => request(`/api/ai/chat-images/${encodeURIComponent(id)}`, { method: "DELETE" }),
  },
  admin: {
    overview: () => request("/api/admin/overview"),
    users: () => request("/api/admin/users"),
    setStatus: (id, status) => request(`/api/admin/users/${encodeURIComponent(id)}/status`, { method: "POST", json: { status } }),
    audit: () => request("/api/admin/audit?limit=60"),
  },
};
