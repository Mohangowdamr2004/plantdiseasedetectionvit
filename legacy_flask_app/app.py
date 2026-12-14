from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import timedelta
import os
import re
import uuid
import logging
from detection import detect_plant_diseases
from datetime import datetime
from zoneinfo import ZoneInfo
import rag_engine


app = Flask(__name__)
app.secret_key = "your_secret_key"
app.permanent_session_lifetime = timedelta(minutes=30)

# Database Configuration
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///users.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# ------------------------------------------------------------------
# Plain email/password auth (no OTP, no SMTP) -- see signin()/signup()
# below. These two checks are intentionally simple free functions
# rather than a class/module: there's no state to carry and nothing
# else in the app needs them, so a dedicated auth.py would just be
# indirection for two one-line rules.
# ------------------------------------------------------------------
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# ASSUMPTION: "strong" here just means "not trivially short," which is
# enough for a capstone demo. Swap in a real password-strength check
# (e.g. requiring mixed case/digits, or a library like `zxcvbn`) if the
# evaluation rubric calls for more.
MIN_PASSWORD_LENGTH = 8


def _is_valid_email(email: str) -> bool:
    return bool(_EMAIL_RE.match(email or ""))


def _is_strong_password(password: str) -> bool:
    return bool(password) and len(password) >= MIN_PASSWORD_LENGTH


# User Model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=True)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

# In app.py (or models.py if separate)
class DetectionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_email = db.Column(db.String(100), db.ForeignKey('user.email'), nullable=False)
    label = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.String(20), nullable=False)
    description = db.Column(db.Text)
    cause = db.Column(db.Text)
    treatment = db.Column(db.Text)
    prevention = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=db.func.current_timestamp())


# Initialize Database
with app.app_context():
    db.create_all()

    # ------------------------------------------------------------------
    # Lightweight migration: User.name is new (added when OTP-based auth
    # was replaced with a plain signup form that collects a name).
    # db.create_all() only creates MISSING TABLES, never adds columns to
    # a table that already exists -- so on an existing users.db (real
    # accounts + detection history already in it) the column has to be
    # added explicitly, or every query would fail with "no such column:
    # user.name". Nullable, no default: existing rows just have no name
    # on file; every new signup populates it going forward. This never
    # touches existing rows or any other table.
    # ------------------------------------------------------------------
    _inspector = inspect(db.engine)
    _user_columns = {col["name"] for col in _inspector.get_columns("user")}
    if "name" not in _user_columns:
        with db.engine.connect() as _conn:
            _conn.execute(text("ALTER TABLE user ADD COLUMN name VARCHAR(100)"))
            _conn.commit()
        logging.getLogger(__name__).info("Migrated users.db: added 'name' column to the user table.")


def _current_user():
    """Look up the logged-in User row from session["user_id"], or None."""
    user_id = session.get("user_id")
    if user_id is None:
        return None
    return db.session.get(User, user_id)


# Upload folder setup
UPLOAD_FOLDER = "temp"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
# Set max upload size to 50 MB
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB

@app.route("/")
def home():
    if "user_id" in session:
        return redirect(url_for("index"))
    # Anonymous visitors see the marketing/landing page (hero + "Get
    # Started" button) instead of being bounced straight to the sign-in
    # form. Logged-in users skip straight past this to the dashboard.
    return render_template("landing.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/capture")
def capture_page():
    """
    Dedicated capture + results page: file upload OR live camera
    capture, with results (including the attention heatmap) shown on
    the same page once analysis finishes. Added alongside the existing
    /index page rather than replacing it — point new navigation links
    here, and fold index.html's own upload UI into this page (or vice
    versa) once you've decided which one to keep.
    """
    if "user_id" not in session:
        flash("You must be logged in to access this page.", "warning")
        return redirect(url_for("signin"))
    return render_template("capture.html")


@app.route("/live-analyzer")
def live_analyzer_page():
    """
    Real-time camera analyzer: live preview + "Capture & Analyze",
    posting each captured frame to the SAME /detect route as the
    existing upload flow (no separate/duplicated prediction code),
    then showing the AI Agricultural Analysis (rag_engine.py) and
    Ask AI panel for that result.
    """
    if "user_id" not in session:
        flash("You must be logged in to access this page.", "warning")
        return redirect(url_for("signin"))
    return render_template("live_analyzer.html", active_nav="live")


@app.route("/ai-assistant")
def ai_assistant_page():
    """
    Standalone "AI Agricultural Assistant" page: pick any plant +
    disease this model actually supports (rag_engine.RAW_LABEL_TO_DOC)
    and ask questions about it via the same /api/ask-ai endpoint the
    live analyzer's per-result "Ask AI" box uses -- no new Q&A logic,
    just a different entry point that doesn't require a prediction
    first.
    """
    if "user_id" not in session:
        flash("You must be logged in to access this page.", "warning")
        return redirect(url_for("signin"))
    # {plant_display_name: [(raw_label, disease_display_name), ...]}
    plants = {}
    for raw_label, doc_key in sorted(rag_engine.RAW_LABEL_TO_DOC.items()):
        doc = rag_engine._get_kb().get_document(doc_key)
        plant_name = doc.get("Plant", raw_label.split("___", 1)[0])
        disease_name = doc.get("Disease", raw_label.split("___", 1)[-1].replace("_", " "))
        plants.setdefault(plant_name, []).append((raw_label, disease_name))
    return render_template("ai_assistant.html", plants=plants, active_nav="assistant")

@app.route("/signin", methods=["GET", "POST"])
def signin():
    message = None
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        user = User.query.filter_by(email=email).first()

        if user is None:
            message = "No account found. Please sign up first."
        elif not check_password_hash(user.password, password):
            message = "Incorrect email or password."
        else:
            session["user_id"] = user.id
            session.permanent = True
            flash("Login successful!", "success")
            return redirect(url_for("index"))

    return render_template("op_auth_signin.html", message=message)

@app.route("/signup", methods=["GET", "POST"])
def signup():
    message = None
    if request.method == "POST":
        name = (request.form.get("signup-name") or "").strip()
        email = (request.form.get("signup-email") or "").strip().lower()
        password = request.form.get("signup-password") or ""
        confirm_password = request.form.get("signup-password-confirm") or ""

        if not name or not email or not password or not confirm_password:
            message = "Please fill in all fields."
        elif not _is_valid_email(email):
            message = "Please enter a valid email address."
        elif not _is_strong_password(password):
            message = f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
        elif password != confirm_password:
            message = "Passwords do not match."
        elif User.query.filter_by(email=email).first():
            # Server-side existence check before any insert -- the
            # try/except below still guards the race where two signups
            # for the same email land between this check and the commit.
            message = "An account with this email already exists. Please login."
        else:
            new_user = User(name=name, email=email, password=generate_password_hash(password))
            db.session.add(new_user)
            try:
                db.session.commit()
            except IntegrityError:
                db.session.rollback()
                message = "An account with this email already exists. Please login."
            else:
                flash("Account created! Please log in.", "success")
                return redirect(url_for("signin"))

    return render_template("op_auth_signup.html", message=message)


# ------------------------------------------------------------------
# JSON API auth routes
# ------------------------------------------------------------------
# These mirror /signin, /signup, /logout above but speak JSON instead
# of rendering templates + redirecting. They exist so a separate
# frontend (e.g. the Streamlit app in AgriVisionAI_frontend) can
# authenticate against this same Flask session/user store using a
# plain requests.Session for cookies, without needing to parse HTML.
# The original /signin /signup /logout routes are left untouched for
# direct browser use.
@app.route("/api/signup", methods=["POST"])
def api_signup():
    data = request.get_json(silent=True) or request.form
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    # confirm_password is optional here (unlike the browser form) so an
    # API caller that only ever sends one password field doesn't break;
    # if it IS sent, it's still enforced to match.
    confirm_password = data.get("confirm_password", password)

    if not email or not password:
        return jsonify({"success": False, "message": "Email and password are required."}), 400
    if not _is_valid_email(email):
        return jsonify({"success": False, "message": "Please enter a valid email address."}), 400
    if not _is_strong_password(password):
        return jsonify({"success": False, "message": f"Password must be at least {MIN_PASSWORD_LENGTH} characters."}), 400
    if password != confirm_password:
        return jsonify({"success": False, "message": "Passwords do not match."}), 400

    existing_user = User.query.filter_by(email=email).first()
    if existing_user:
        return jsonify({"success": False, "message": "An account with this email already exists. Please login."}), 409

    new_user = User(name=name or email.split("@")[0], email=email, password=generate_password_hash(password))
    db.session.add(new_user)
    try:
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        return jsonify({"success": False, "message": "An account with this email already exists. Please login."}), 409

    return jsonify({"success": True, "message": "Account created. Please log in.", "email": email})


@app.route("/api/signin", methods=["POST"])
def api_signin():
    data = request.get_json(silent=True) or request.form
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    user = User.query.filter_by(email=email).first()
    if user is None:
        return jsonify({"success": False, "message": "No account found. Please sign up first."}), 404
    if not check_password_hash(user.password, password):
        return jsonify({"success": False, "message": "Incorrect email or password."}), 401

    session["user_id"] = user.id
    session.permanent = True
    return jsonify({"success": True, "message": "Login successful.", "email": user.email})


@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.clear()
    return jsonify({"success": True})


@app.route("/api/session")
def api_session():
    current_user = _current_user()
    return jsonify({
        "logged_in": current_user is not None,
        "email": current_user.email if current_user else None,
    })


@app.route("/index")
def index():
    if "user_id" not in session:
        flash("You must be logged in to access this page.", "warning")
        return redirect(url_for("signin"))
    return render_template("index.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("signin"))


# ------------------------------------------------------------------
# Dead routes from the OTP era (removed -- see signin()/signup() above).
# A browser tab, bookmark, or back-button history from before that
# change can still land on these; redirect to sign-in instead of a bare
# 404, which reads as "the login is broken" rather than "this old link
# no longer applies."
# ------------------------------------------------------------------
@app.route("/verify-otp", methods=["GET", "POST"])
@app.route("/resend-otp", methods=["GET", "POST"])
def _removed_otp_route():
    flash("Please sign in again.", "info")
    return redirect(url_for("signin"))


@app.route("/api/verify-otp", methods=["POST"])
def _removed_api_verify_otp():
    return jsonify({
        "success": False,
        "message": "OTP verification was removed. Sign in with /api/signin instead.",
    }), 410


@app.route('/detect', methods=['POST'])
def detect_disease():
    image = request.files.get('image')
    lang = request.form.get('lang', 'en')  # Default to English if not provided

    if not image:
        return jsonify({"error": "No image uploaded."}), 400

    # One UUID per upload, reused both for the temp filename and as the
    # explainability pipeline's unique_id (static/generated/attention_heatmap_<id>.jpg,
    # affected_region_<id>.jpg) -- so concurrent users' generated images
    # never collide, and there's one identifier per request instead of two.
    request_id = uuid.uuid4().hex
    temp_filename = os.path.join(app.config["UPLOAD_FOLDER"], f"{request_id}.jpg")
    image.save(temp_filename)

    results = detect_plant_diseases(temp_filename, lang=lang, unique_id=request_id)
    os.remove(temp_filename)

    # Save result to DB
    current_user = _current_user()
    if current_user and isinstance(results, list) and results:
        result = results[0]  # only saving top result
        history = DetectionHistory(
            user_email=current_user.email,
            label=result["label"],
            confidence=result["confidence"],
            description=result["description"],
            cause=result["cause"],
            treatment=result["treatment"],
            prevention=result["prevention"]
        )
        db.session.add(history)
        db.session.commit()

    return jsonify({"results": results})


# ------------------------------------------------------------------
# RAG endpoints (rag_engine.py). Neither of these calls the ViT model
# or detection.py -- they only take a label ALREADY produced by
# /detect above and look up agricultural knowledge for it. Left
# unauthenticated like /detect itself (no DB write, no user data),
# consistent with the existing route's pattern.
# ------------------------------------------------------------------
@app.route('/api/ai-analysis', methods=['POST'])
def ai_analysis():
    """
    Given a raw disease label from a /detect response (e.g.
    "Tomato___Early_blight"), returns the 8-part AI Agricultural
    Analysis assembled from knowledge_base/ via rag_engine.py. Purely
    a knowledge lookup -- does not re-run or touch the classifier.
    """
    data = request.get_json(silent=True) or {}
    raw_label = data.get("raw_label")
    confidence = data.get("confidence", "")

    if not raw_label:
        return jsonify({"error": "raw_label is required."}), 400

    analysis = rag_engine.explain_prediction(raw_label, confidence)
    return jsonify({"analysis": analysis})


@app.route('/api/ask-ai', methods=['POST'])
def ask_ai():
    """
    Given a raw disease label and a free-text question, returns a
    grounded answer via rag_engine.answer_question() -- retrieval
    scoped to that disease's knowledge_base document, template-
    assembled from the retrieved text only. Never calls the ViT model.
    """
    data = request.get_json(silent=True) or {}
    raw_label = data.get("raw_label")
    question = (data.get("question") or "").strip()

    if not raw_label:
        return jsonify({"error": "raw_label is required."}), 400
    if not question:
        return jsonify({"error": "question is required."}), 400

    answer = rag_engine.answer_question(raw_label, question)
    return jsonify(answer)


@app.route('/history')
def view_history():
    current_user = _current_user()
    if not current_user:
        flash("You must be logged in to view your history.", "warning")
        return redirect(url_for("signin"))

    history = DetectionHistory.query.filter_by(user_email=current_user.email).order_by(DetectionHistory.timestamp.desc()).all()
    return render_template("history.html", history=history)

@app.route("/get-history")
def get_history():
    current_user = _current_user()
    if not current_user:
        return jsonify({"history": []})

    records = DetectionHistory.query.filter_by(user_email=current_user.email).order_by(DetectionHistory.timestamp.desc()).all()

    history_data = []
    for h in records:
        history_data.append({
            "label": h.label,
            "confidence": h.confidence,
            "description": h.description,
            "cause": h.cause,
            "treatment": h.treatment,
            "prevention": h.prevention,
            "timestamp": h.timestamp.replace(tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %I:%M %p"),
        })

    return jsonify({"history": history_data})


@app.route("/clear-history", methods=["POST"])
def clear_history():
    current_user = _current_user()
    if not current_user:
        return jsonify({"success": False}), 403

    DetectionHistory.query.filter_by(user_email=current_user.email).delete()
    db.session.commit()
    return jsonify({"success": True})



# ------------------------------------------------------------------
# Error handlers
# ------------------------------------------------------------------
# The capture page talks to /detect via fetch() and expects JSON back
# even on failure, so these return JSON rather than Flask's default
# HTML error pages. Browser-rendered routes already handle their own
# errors via flash() messages above.
@app.errorhandler(413)
def file_too_large(e):
    return jsonify({"error": "That file is too large. Please upload an image under 50MB."}), 413


@app.errorhandler(500)
def server_error(e):
    logging.getLogger(__name__).error(f"Unhandled server error: {e}")
    return jsonify({"error": "Something went wrong on our end. Please try again."}), 500


if __name__ == "__main__":
    app.run(debug=True)  # Change to False in production
