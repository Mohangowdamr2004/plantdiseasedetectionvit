"""
config.py
---------
Central configuration for the AgriVision AI frontend.

Keep all "things that will change later" (API URL, branding text,
timeouts, etc.) in this single file so the rest of the app never
hard-codes them.
"""

# ------------------------------------------------------------------
# Branding
# ------------------------------------------------------------------
APP_NAME = "AgriVision AI"
APP_TAGLINE = "Smart Plant Disease Detection & Treatment Guidance"
APP_ICON = "🌿"

INSTITUTION_NAME = "Siddaganga Institute of Technology"
INSTITUTION_CITY = "Tumakuru"
DEPARTMENT_NAME = "Department of Computer Science & Engineering"
PROJECT_TITLE = (
    "Plant Disease Detection and Treatment Recommendation "
    "Using Deep Learning (Vision Transformer)"
)

PROJECT_TEAM = [
    "JHENKAR S",
    "MOHAN GOWDA MR",
    "NANDA KUMAR",
    "LIKHITH D S",
]

PROJECT_GUIDE_NAME = "Ms. Yamuna"
PROJECT_GUIDE_DESIGNATION = "Assistant Professor"
PROJECT_GUIDE_DEPARTMENT = "Department of CSE"

# ------------------------------------------------------------------
# Future backend (Flask + Vision Transformer) integration
# ------------------------------------------------------------------
# Change this single value once the real backend is deployed/running.
# Nothing else in the frontend needs to change.
API_BASE_URL = "http://localhost:5000"

PREDICT_ENDPOINT = "/detect"

# Auth + history endpoints (see app.py's /api/* JSON routes, and the
# existing /get-history, /clear-history routes).
SIGNIN_ENDPOINT = "/api/signin"
SIGNUP_ENDPOINT = "/api/signup"
LOGOUT_ENDPOINT = "/api/logout"
HISTORY_ENDPOINT = "/get-history"
CLEAR_HISTORY_ENDPOINT = "/clear-history"

# Network behaviour when calling the future backend.
REQUEST_TIMEOUT_SECONDS = 15

# ------------------------------------------------------------------
# Upload constraints
# ------------------------------------------------------------------
ALLOWED_IMAGE_TYPES = ["jpg", "jpeg", "png"]
MAX_IMAGE_SIZE_MB = 10

# ------------------------------------------------------------------
# Navigation
# ------------------------------------------------------------------
PAGE_LOGIN = "login"
PAGE_HOME = "home"
PAGE_DETECTION = "detection"
PAGE_HISTORY = "history"
PAGE_HOW_IT_WORKS = "how_it_works"
PAGE_ABOUT = "about"
PAGE_CONTACT = "contact"

NAV_ITEMS = [
    (PAGE_HOME, "🏠  Dashboard"),
    (PAGE_DETECTION, "🔬  Disease Detection"),
    (PAGE_HISTORY, "🕘  Detection History"),
    (PAGE_HOW_IT_WORKS, "⚙️  How It Works"),
    (PAGE_ABOUT, "👥  About Us"),
    (PAGE_CONTACT, "📋  Contact / Project Info"),
]
