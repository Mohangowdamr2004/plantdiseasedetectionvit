"""
config.py
---------
Backend configuration. Everything is read from environment variables with safe defaults.

Secrets: there is NO hard-coded secret. In development a random per-process SECRET_KEY is
generated if PLANTIFY_SECRET_KEY is unset; with PLANTIFY_ENV=production a missing key is a
startup error. The key also keys the one-time-code / CSRF / rate-limit hashes (V7 premium accounts).
"""

import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent


def _dotenv_value(raw):
    """A quoted value is taken verbatim (so a password may contain '#'); an unquoted value ends at the first ' #' (the inline comments used in backend/.env.example)."""
    v = raw.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        return v[1:-1]
    if v and v[0] in "\"'":                                      # a quoted value followed by a comment:  "value"   # note
        end = v.find(v[0], 1)
        if end > 0:
            return v[1:end]
    for i, ch in enumerate(v):
        if ch == "#" and (i == 0 or v[i - 1].isspace()):
            return v[:i].strip()
    return v


def _load_dotenv(path):
    """Optional backend/.env (git-ignored): KEY=VALUE lines, '#' comments. Real environment variables always win. This is how the delivery credentials are supplied without
    being written into the code (see backend/.env.example). No dependency, no export of the file's content anywhere."""
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), _dotenv_value(value)
            if key and key not in os.environ and value != "":
                os.environ[key] = value
    except OSError:
        pass


_load_dotenv(BASE_DIR / ".env")


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


class Config:
    PROJECT_ROOT = PROJECT_ROOT
    ENV = os.environ.get("PLANTIFY_ENV", "development")
    DEBUG = os.environ.get("PLANTIFY_DEBUG", "0") == "1"
    TESTING = False

    SECRET_KEY = os.environ.get("PLANTIFY_SECRET_KEY") or None  # resolved in create_app

    HOST = os.environ.get("PLANTIFY_HOST", "127.0.0.1")
    PORT = _env_int("PLANTIFY_PORT", 5000)

    # --- uploads (images are processed in memory; nothing is written to disk) ---
    MAX_UPLOAD_MB = _env_int("PLANTIFY_MAX_UPLOAD_MB", 8)
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
    ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
    MIN_IMAGE_DIMENSION = 64
    MAX_IMAGE_PIXELS = 40_000_000  # decompression-bomb guard

    # --- models ---
    DEVICE = os.environ.get("PLANTIFY_DEVICE", "auto")  # auto | cpu | cuda
    MODEL_VRAM_BUDGET_MB = _env_float("PLANTIFY_MODEL_VRAM_BUDGET_MB", 1100)  # resident classifier weights on the GPU (LRU eviction above this)
    MODEL_REGISTRY_FILE = Path(os.environ.get("PLANTIFY_MODEL_REGISTRY", BASE_DIR / "model_registry.json"))
    CLASS_MAPPING_FILE = PROJECT_ROOT / "ml" / "data" / "class_mapping.json"
    PERFORMANCE_REPORT_FILE = PROJECT_ROOT / "ml" / "reports" / "model_comparison.json"
    LOW_CONFIDENCE_THRESHOLD = _env_float("PLANTIFY_LOW_CONFIDENCE", 0.60)
    TOP_K = 3

    # --- knowledge (read-only, preserved legacy assets) ---
    KNOWLEDGE_BASE_DIR = Path(os.environ.get("PLANTIFY_KB_DIR", PROJECT_ROOT / "legacy_flask_app" / "knowledge_base"))
    DISEASE_DESCRIPTIONS_FILE = Path(os.environ.get(
        "PLANTIFY_DISEASE_JSON", PROJECT_ROOT / "legacy_flask_app" / "disease_description.json"))

    # image validation (quality / plant presence / OOD / uncertainty); set PLANTIFY_VALIDATION=off to disable
    VALIDATION_ENABLED = os.environ.get("PLANTIFY_VALIDATION", "on").lower() != "off"
    VALIDATION_DIR = Path(os.environ.get("PLANTIFY_VALIDATION_DIR", BASE_DIR / "validation_artifacts"))

    # image-aware analysis (three models + local vector database + verification)
    # v3 profile (real-world fine-tuned models + measured three-state policy) is the default; backend/analysis_config.json (original profile, preserved unchanged) stays selectable via PLANTIFY_ANALYSIS_CONFIG
    ANALYSIS_CONFIG_FILE = Path(os.environ.get("PLANTIFY_ANALYSIS_CONFIG", BASE_DIR / "analysis_config_v3.json"))
    RAG_STORE_DIR = Path(os.environ.get("PLANTIFY_RAG_STORE", BASE_DIR / "rag_store"))
    FEEDBACK_DB = Path(os.environ.get("PLANTIFY_FEEDBACK_DB", BASE_DIR / "instance" / "feedback.db"))
    FEEDBACK_IMAGES_DIR = Path(os.environ.get("PLANTIFY_FEEDBACK_IMAGES", BASE_DIR / "instance" / "feedback_images"))

    REFERENCE_DIR = Path(os.environ.get("PLANTIFY_REFERENCE_DIR", BASE_DIR / "reference_images"))

    INTENT_MODEL_FILE = Path(os.environ.get("PLANTIFY_INTENT_MODEL", PROJECT_ROOT / "ml" / "chatbot" / "runs" / "intent_gru_v1" / "best.pt"))

    # --- history ---
    HISTORY_DB = Path(os.environ.get("PLANTIFY_HISTORY_DB", BASE_DIR / "instance" / "history.db"))
    HISTORY_MAX_ROWS_PER_CLIENT = 200

    # --- accounts (V7 premium): ONE application database (the same file as the anonymous history), private user files, sessions, password sign-in ---
    APP_DB = Path(os.environ["PLANTIFY_APP_DB"]) if os.environ.get("PLANTIFY_APP_DB") else None          # default: HISTORY_DB (no second database)
    USER_FILES_DIR = Path(os.environ["PLANTIFY_USER_FILES"]) if os.environ.get("PLANTIFY_USER_FILES") else None  # default: <db folder>/user_files (avatars, retained photographs)
    SESSION_COOKIE_NAME = "plantify_session"
    SESSION_COOKIE_SECURE = os.environ.get("PLANTIFY_COOKIE_SECURE", "1" if ENV == "production" else "0") == "1"   # set to 1 whenever the site is served over HTTPS
    # a normal sign-in: browser-session cookie, 2 h idle / 12 h absolute. "Remember me": persistent cookie, 7 days idle / 30 days absolute
    SESSION_IDLE_SECONDS = _env_int("PLANTIFY_SESSION_IDLE_SECONDS", 2 * 3600)
    SESSION_ABSOLUTE_SECONDS = _env_int("PLANTIFY_SESSION_ABSOLUTE_SECONDS", 12 * 3600)
    REMEMBER_IDLE_SECONDS = _env_int("PLANTIFY_REMEMBER_IDLE_SECONDS", 7 * 24 * 3600)
    REMEMBER_ABSOLUTE_SECONDS = _env_int("PLANTIFY_REMEMBER_ABSOLUTE_SECONDS", 30 * 24 * 3600)
    SESSION_ROTATE_SECONDS = _env_int("PLANTIFY_SESSION_ROTATE_SECONDS", 15 * 60)
    # password hashing (Argon2id; argon2-cffi's defaults = the RFC 9106 low-memory profile: 64 MiB, 3 passes, 4 lanes). Raising them re-hashes at the next sign-in.
    PASSWORD_TIME_COST = _env_int("PLANTIFY_PASSWORD_TIME_COST", 3)
    PASSWORD_MEMORY_KIB = _env_int("PLANTIFY_PASSWORD_MEMORY_KIB", 65536)
    PASSWORD_PARALLELISM = _env_int("PLANTIFY_PASSWORD_PARALLELISM", 4)
    # brute-force limits (15-minute window): failed sign-ins per client address and per account identifier; registrations per client address per hour
    LOGIN_FAILS_PER_15MIN_IP = _env_int("PLANTIFY_LOGIN_FAILS_PER_15MIN_IP", 30)
    LOGIN_FAILS_PER_15MIN_ID = _env_int("PLANTIFY_LOGIN_FAILS_PER_15MIN_ID", 8)
    REGISTER_PER_HOUR_IP = _env_int("PLANTIFY_REGISTER_PER_HOUR_IP", 10)
    TRUSTED_PROXY_COUNT = _env_int("PLANTIFY_TRUSTED_PROXIES", 0)   # >0 only behind a reverse proxy you control (then X-Forwarded-For is trusted for rate limiting)
    # analysis requires a signed-in user when serving production traffic (development / tests keep the anonymous API that the original project exposed)
    REQUIRE_AUTH_FOR_ANALYSIS = os.environ.get("PLANTIFY_REQUIRE_AUTH", "1" if ENV == "production" else "0") == "1"
    ACTIVITY_RETENTION_DAYS = _env_int("PLANTIFY_ACTIVITY_RETENTION_DAYS", 365)
    AUDIT_RETENTION_DAYS = _env_int("PLANTIFY_AUDIT_RETENTION_DAYS", 400)

    # --- CORS (React dev server) ---
    CORS_ORIGINS = [o.strip() for o in os.environ.get(
        "PLANTIFY_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]


def resolve_secret_key(secret, env):
    """Returns a usable secret key or raises in production when none is configured."""
    if secret:
        return secret
    if env == "production":
        raise RuntimeError("PLANTIFY_SECRET_KEY must be set when PLANTIFY_ENV=production")
    return secrets.token_hex(32)
