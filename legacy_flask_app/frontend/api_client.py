"""
api_client.py
-------------
Isolated client for talking to the real Flask backend's /detect route
(see the project's app.py / detection.py — not modified by this
frontend). This is the ONLY file that should know about that network
call. No other frontend file should call `requests` directly.

IMPORTANT:
This module never fabricates a prediction. If the backend is not
running, unreachable, slow, or returns something unexpected, it
returns a clearly-labelled error result instead of pretending to
have a result.

Actual backend contract (see app.py):

    POST /detect
    multipart form fields:
        image: the uploaded file  (request.files.get('image'))
        lang:  language code, optional, defaults to 'en'
                (request.form.get('lang', 'en'))

    Responses seen from app.py / detection.py:
        400  {"error": "No image uploaded."}
        200  {"results": [
                 {
                     "label": "...",
                     "confidence": "83.24%",   # already-formatted string
                     "description": "...",
                     "cause": "...",
                     "treatment": "...",
                     "prevention": "..."
                 }
             ]}
        200  {"results": []}                       # nothing detected
        200  {"results": {"error": "..."}}          # detection.py caught
                                                       an internal exception
"""

from dataclasses import dataclass, field
from typing import Any, Optional

import requests
import streamlit as st

from config import (
    API_BASE_URL,
    CLEAR_HISTORY_ENDPOINT,
    HISTORY_ENDPOINT,
    LOGOUT_ENDPOINT,
    PREDICT_ENDPOINT,
    REQUEST_TIMEOUT_SECONDS,
    SIGNIN_ENDPOINT,
    SIGNUP_ENDPOINT,
)


# ------------------------------------------------------------------
# Shared session (cookies)
# ------------------------------------------------------------------
# Streamlit re-runs this whole script top-to-bottom on every
# interaction, so a plain module-level requests.Session() would be
# recreated (and its login cookie lost) on every rerun in some
# execution contexts. Stashing it in st.session_state keeps the same
# Flask session cookie for the lifetime of the browser tab, which is
# what lets /get-history and /clear-history recognize the logged-in
# user without re-sending credentials on every call.
def _get_http_session() -> requests.Session:
    if "_backend_http_session" not in st.session_state:
        st.session_state._backend_http_session = requests.Session()
    return st.session_state._backend_http_session


# ------------------------------------------------------------------
# Result object
# ------------------------------------------------------------------
@dataclass
class PredictionResponse:
    """Normalized result returned to the UI layer.

    status is one of:
        "success"              -> a result was returned
        "empty"                -> backend responded but found nothing
        "backend_unavailable"  -> could not connect to the API
        "timeout"               -> request took too long
        "invalid_response"      -> backend replied but shape was wrong
        "server_error"           -> backend replied with an HTTP error
        "client_error"           -> something went wrong on our side
    """

    status: str
    message: str
    label: Optional[str] = None
    confidence: Optional[str] = None  # backend already formats this as "83.24%"
    description: Optional[str] = None
    cause: Optional[str] = None
    treatment: Optional[str] = None
    prevention: Optional[str] = None
    # PNG bytes, base64-encoded, or None if the backend's explainability
    # step failed for this image (see model_inference.py / vit_explainability.py) --
    # never required, so an older backend response without this key
    # still parses into a valid PredictionResponse with heatmap_base64=None.
    heatmap_base64: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.status == "success"


# ------------------------------------------------------------------
# Friendly messages shown to the end user (not raw tracebacks)
# ------------------------------------------------------------------
_MESSAGES = {
    "backend_unavailable": (
        "AI prediction service is currently unavailable. "
        "Please make sure the backend server is running, then try again."
    ),
    "timeout": (
        "The AI prediction service took too long to respond. "
        "Please try again later."
    ),
    "invalid_response": "Unable to process the prediction result.",
    "server_error": (
        "The AI prediction service reported an error while processing "
        "your image. Please try again later."
    ),
    "client_error": "Something went wrong while sending your image for analysis.",
    "empty": "The AI service did not detect any recognizable disease in this image.",
}

_RESULT_KEYS = {"label", "confidence", "description", "cause", "treatment", "prevention"}


def predict_disease(
    image_bytes: bytes, filename: str, lang: str = "en"
) -> PredictionResponse:
    """Send an uploaded leaf image to the backend's /detect route.

    This function performs NO local prediction of any kind. It only
    forwards the image to `API_BASE_URL + PREDICT_ENDPOINT` and
    normalizes whatever comes back (or doesn't).
    """
    url = f"{API_BASE_URL.rstrip('/')}{PREDICT_ENDPOINT}"

    try:
        files = {"image": (filename, image_bytes)}
        data = {"lang": lang}
        # Use the shared session (not a bare `requests.post`) so this
        # call carries the same login cookie as signin/signup. That's
        # what lets app.py's /detect route attribute the result to the
        # logged-in user and save it to DetectionHistory.
        response = _get_http_session().post(
            url, files=files, data=data, timeout=REQUEST_TIMEOUT_SECONDS
        )
    except requests.exceptions.Timeout:
        return PredictionResponse(status="timeout", message=_MESSAGES["timeout"])
    except requests.exceptions.ConnectionError:
        return PredictionResponse(
            status="backend_unavailable", message=_MESSAGES["backend_unavailable"]
        )
    except requests.exceptions.RequestException:
        return PredictionResponse(status="client_error", message=_MESSAGES["client_error"])

    if response.status_code >= 500:
        return PredictionResponse(status="server_error", message=_MESSAGES["server_error"])

    try:
        payload: dict[str, Any] = response.json()
    except ValueError:
        return PredictionResponse(
            status="invalid_response", message=_MESSAGES["invalid_response"]
        )

    # 400 case: {"error": "No image uploaded."}
    if response.status_code >= 400:
        return PredictionResponse(
            status="invalid_response",
            message=payload.get("error") or _MESSAGES["invalid_response"],
        )

    results = payload.get("results")

    # detection.py caught an internal exception: {"results": {"error": "..."}}
    if isinstance(results, dict) and "error" in results:
        return PredictionResponse(status="server_error", message=_MESSAGES["server_error"])

    # Nothing detected: {"results": []}
    if isinstance(results, list) and not results:
        return PredictionResponse(status="empty", message=_MESSAGES["empty"])

    # Expected success case: {"results": [ {label, confidence, ...} ]}
    if isinstance(results, list) and results and isinstance(results[0], dict):
        item = results[0]
        if not _RESULT_KEYS.issubset(item.keys()):
            return PredictionResponse(
                status="invalid_response", message=_MESSAGES["invalid_response"]
            )
        return PredictionResponse(
            status="success",
            message="",
            label=item.get("label"),
            confidence=item.get("confidence"),
            description=item.get("description"),
            cause=item.get("cause"),
            treatment=item.get("treatment"),
            prevention=item.get("prevention"),
            # Not in _RESULT_KEYS (not required) -- .get() returns None
            # against a backend response that doesn't include it yet.
            heatmap_base64=item.get("heatmap_base64"),
        )

    return PredictionResponse(status="invalid_response", message=_MESSAGES["invalid_response"])


def fetch_supported_crops() -> Optional[list]:
    """Placeholder for a future endpoint that would return the trained
    model's actual supported classes (e.g. derived from
    disease_description.json). Returns None until that endpoint exists
    — the UI shows a "coming from the trained model" placeholder when
    this returns None. No crop/class names are invented here.
    """
    return None


# ------------------------------------------------------------------
# Auth (see app.py's /api/signin, /api/signup, /api/logout)
# ------------------------------------------------------------------
@dataclass
class AuthResponse:
    """Normalized result of a signin/signup/logout call."""

    success: bool
    message: str
    email: Optional[str] = None


_AUTH_MESSAGES = {
    "backend_unavailable": (
        "Could not reach the AgriVision AI backend. Please make sure "
        "the Flask server is running, then try again."
    ),
    "timeout": "The backend took too long to respond. Please try again.",
    "invalid_response": "The backend returned an unexpected response.",
}


def _post_auth(endpoint: str, payload: dict) -> AuthResponse:
    url = f"{API_BASE_URL.rstrip('/')}{endpoint}"
    session = _get_http_session()

    try:
        response = session.post(url, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.exceptions.Timeout:
        return AuthResponse(success=False, message=_AUTH_MESSAGES["timeout"])
    except requests.exceptions.ConnectionError:
        return AuthResponse(success=False, message=_AUTH_MESSAGES["backend_unavailable"])
    except requests.exceptions.RequestException:
        return AuthResponse(success=False, message=_AUTH_MESSAGES["backend_unavailable"])

    try:
        data: dict[str, Any] = response.json()
    except ValueError:
        return AuthResponse(success=False, message=_AUTH_MESSAGES["invalid_response"])

    return AuthResponse(
        success=bool(data.get("success")),
        message=data.get("message", ""),
        email=data.get("email"),
    )


def signin(email: str, password: str) -> AuthResponse:
    """Authenticate against the real Flask user store (app.py's User
    table). On success, the Flask session cookie is stored in the
    shared requests.Session so subsequent /detect, /get-history and
    /clear-history calls are recognized as this user."""
    return _post_auth(SIGNIN_ENDPOINT, {"email": email, "password": password})


def signup(email: str, password: str) -> AuthResponse:
    """Create a new user in the real backend and log them in."""
    return _post_auth(SIGNUP_ENDPOINT, {"email": email, "password": password})


def logout() -> AuthResponse:
    """Clear the backend session. The local requests.Session is reset
    afterwards so no stale cookie lingers client-side."""
    result = _post_auth(LOGOUT_ENDPOINT, {})
    st.session_state._backend_http_session = requests.Session()
    return result


# ------------------------------------------------------------------
# Detection history (see app.py's /get-history, /clear-history)
# ------------------------------------------------------------------
@dataclass
class HistoryResponse:
    status: str  # "success" | "backend_unavailable" | "timeout" | "invalid_response"
    message: str = ""
    records: list = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.status == "success"


def fetch_history() -> HistoryResponse:
    """Fetch this user's saved detection history. Requires an active
    login session (see signin()) — if the backend doesn't recognize
    the session it simply returns an empty list, same as app.py's
    /get-history route does for anonymous requests."""
    url = f"{API_BASE_URL.rstrip('/')}{HISTORY_ENDPOINT}"
    session = _get_http_session()

    try:
        response = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.exceptions.Timeout:
        return HistoryResponse(status="timeout", message=_AUTH_MESSAGES["timeout"])
    except requests.exceptions.ConnectionError:
        return HistoryResponse(status="backend_unavailable", message=_AUTH_MESSAGES["backend_unavailable"])
    except requests.exceptions.RequestException:
        return HistoryResponse(status="backend_unavailable", message=_AUTH_MESSAGES["backend_unavailable"])

    try:
        data: dict[str, Any] = response.json()
    except ValueError:
        return HistoryResponse(status="invalid_response", message=_AUTH_MESSAGES["invalid_response"])

    records = data.get("history")
    if not isinstance(records, list):
        return HistoryResponse(status="invalid_response", message=_AUTH_MESSAGES["invalid_response"])

    return HistoryResponse(status="success", records=records)


def clear_history() -> bool:
    """Delete this user's saved detection history. Returns True only
    if the backend confirms success."""
    url = f"{API_BASE_URL.rstrip('/')}{CLEAR_HISTORY_ENDPOINT}"
    session = _get_http_session()

    try:
        response = session.post(url, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.exceptions.RequestException:
        return False

    try:
        data: dict[str, Any] = response.json()
    except ValueError:
        return False

    return bool(data.get("success"))
