"""
Accounts, profiles and preferences.

Every query that returns or changes user data is scoped by the user id taken from the authenticated SESSION (never from the request body or URL).
A username and a password (stored only as an Argon2id hash) are the sign-in credentials; the e-mail address is a unique contact address (it is not verified).
"""

import io
import json
import re
import sqlite3
import time
import uuid
from pathlib import Path

from PIL import Image, ImageOps

FARMING_ROLES = {"farmer": "Farmer", "student": "Agricultural student", "researcher": "Researcher", "professional": "Agricultural professional", "general": "General user"}
LANGUAGES = {"en": "English", "hi": "हिन्दी (Hindi)", "ta": "தமிழ் (Tamil)", "te": "తెలుగు (Telugu)", "kn": "ಕನ್ನಡ (Kannada)", "ml": "മലയാളം (Malayalam)", "mr": "मराठी (Marathi)",
             "bn": "বাংলা (Bengali)", "es": "Español", "fr": "Français"}
THEMES = ("system", "light", "dark")
NAME_RE = re.compile(r"^[^\x00-\x1f<>]{1,100}$")
AVATAR_PX = 256
MAX_AVATAR_BYTES = 2 * 1024 * 1024


class UserError(ValueError):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


class Taken(Exception):
    """The username or e-mail address already belongs to an account. `field` is 'username' or 'email'."""

    def __init__(self, field):
        super().__init__(field)
        self.field = field


def _place(value, field):
    if value is None:
        return None
    if not isinstance(value, str) or len(value.strip()) > 80 or re.search(r"[\x00-\x1f<>]", value):
        raise UserError("invalid_field", f"'{field}' must be plain text of at most 80 characters.")
    return value.strip() or None


class UserService:
    def __init__(self, db, files_dir, supported_crops):
        self.db, self.files_dir = db, Path(files_dir)
        self.avatar_dir, self.images_dir = self.files_dir / "avatars", self.files_dir / "images"
        self._crops = supported_crops                       # callable -> list of crop names

    def crops(self):
        try:
            return list(self._crops())
        except Exception:  # noqa: BLE001
            return []

    # ------------------------------------------------------------------ lookups
    def find_by_email(self, address):
        with self.db.read() as c:
            return c.execute("SELECT * FROM users WHERE email=?", (address,)).fetchone()

    def find_by_username(self, username):
        with self.db.read() as c:
            return c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()

    def find_by_identifier(self, identifier):
        """The account for a normalised sign-in identifier: an e-mail address (contains '@', which a username never does) or a username."""
        return self.find_by_email(identifier) if "@" in identifier else self.find_by_username(identifier)

    def get(self, user_id):
        with self.db.read() as c:
            return c.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()

    # ------------------------------------------------------------------ registration
    def validate_profile_input(self, data, creating=False):
        """Validated, normalised profile fields from a request body (only the keys present are returned)."""
        out = {}
        if "full_name" in data or creating:
            name = data.get("full_name")
            if not isinstance(name, str) or not NAME_RE.match(name.strip()):
                raise UserError("invalid_name", "Enter your full name (1-100 characters).")
            out["full_name"] = re.sub(r"\s+", " ", name.strip())
        if "language" in data or creating:
            lang = data.get("language", "en")
            if lang not in LANGUAGES:
                raise UserError("invalid_language", "Choose one of the listed languages.")
            out["language"] = lang
        for f in ("country", "state", "district"):
            if f in data:
                out[f] = _place(data.get(f), f)
        if "farming_role" in data:
            fr = data.get("farming_role")
            if fr not in (None, "") and fr not in FARMING_ROLES:
                raise UserError("invalid_farming_role", "Choose one of the listed roles.")
            out["farming_role"] = fr or None
        if "preferred_crops" in data:
            crops = data.get("preferred_crops")
            if not isinstance(crops, list) or len(crops) > 40 or not all(isinstance(x, str) for x in crops):
                raise UserError("invalid_crops", "'preferred_crops' must be a list of crop names.")
            known = {c.lower(): c for c in self.crops()}
            bad = [x for x in crops if x.lower() not in known]
            if bad:
                raise UserError("invalid_crops", "Choose crops that Plantify supports.")
            out["preferred_crops"] = sorted({known[x.lower()] for x in crops})
        return out

    @staticmethod
    def _taken_field(exc):
        text = str(exc)
        return "email" if "users.email" in text else "username"

    def create(self, username, email, password_hash, fields, persistent=False, user_agent=None, session_factory=None, activity=None):
        """Creates the account in ONE transaction (user, profile, preferences, first session, 'registration' activity). `username` / `email` are normalised and the
        password is already hashed. Raises Taken when either is in use (the UNIQUE constraints decide, so two simultaneous requests cannot create two accounts)."""
        now, uid = time.time(), uuid.uuid4().hex
        try:
            with self.db.tx() as c:
                c.execute("INSERT INTO users (id, full_name, username, email, password_hash, password_changed_at, created_at, updated_at, last_login_at) VALUES (?,?,?,?,?,?,?,?,?)",
                          (uid, fields["full_name"], username, email, password_hash, now, now, now, now))
                c.execute("INSERT INTO user_profiles (user_id, language, country, state, district, farming_role, updated_at) VALUES (?,?,?,?,?,?,?)",
                          (uid, fields.get("language", "en"), fields.get("country"), fields.get("state"), fields.get("district"), fields.get("farming_role"), now))
                c.execute("INSERT INTO user_preferences (user_id, updated_at) VALUES (?,?)", (uid, now))
                for crop in fields.get("preferred_crops", []):
                    c.execute("INSERT INTO user_preferred_crops (user_id, crop) VALUES (?,?)", (uid, crop))
                if activity:
                    activity.record(uid, "registration", {"method": "password"}, conn=c)
                session = session_factory(uid, c) if session_factory else None
        except sqlite3.IntegrityError as exc:
            raise Taken(self._taken_field(exc)) from None
        return uid, session

    # ------------------------------------------------------------------ identity and password changes
    def update_identity(self, user_id, username=None, email=None):
        """Changes the username and / or the e-mail address (already normalised). Raises Taken on a clash. Returns the list of fields that really changed."""
        changed = []
        try:
            with self.db.tx() as c:
                cur = c.execute("SELECT username, email FROM users WHERE id=?", (user_id,)).fetchone()
                if cur is None:
                    raise UserError("not_found", "Account not found.", 404)
                sets, vals = [], []
                if username is not None and username != cur["username"]:
                    sets.append("username=?"), vals.append(username), changed.append("username")
                if email is not None and email != cur["email"]:
                    sets.append("email=?"), vals.append(email), changed.append("email")
                if sets:
                    c.execute("UPDATE users SET " + ", ".join(sets) + ", updated_at=? WHERE id=?", (*vals, time.time(), user_id))
        except sqlite3.IntegrityError as exc:
            raise Taken(self._taken_field(exc)) from None
        return changed

    def set_password(self, user_id, password_hash, conn=None):
        sql, args = "UPDATE users SET password_hash=?, password_changed_at=?, updated_at=? WHERE id=?", (password_hash, time.time(), time.time(), user_id)
        if conn is not None:
            conn.execute(sql, args)
        else:
            with self.db.tx() as c:
                c.execute(sql, args)

    # ------------------------------------------------------------------ views
    def serialize(self, user_id):
        with self.db.read() as c:
            u = c.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
            if u is None:
                return None
            p = c.execute("SELECT * FROM user_profiles WHERE user_id=?", (user_id,)).fetchone()
            pr = c.execute("SELECT * FROM user_preferences WHERE user_id=?", (user_id,)).fetchone()
            crops = [r["crop"] for r in c.execute("SELECT crop FROM user_preferred_crops WHERE user_id=? ORDER BY crop", (user_id,))]
        completion = self._completion(u, p, crops)
        return {
            "id": u["id"], "full_name": u["full_name"], "role": u["role"], "status": u["status"], "created_at": u["created_at"], "last_login_at": u["last_login_at"],
            "username": u["username"], "email": u["email"], "has_password": u["password_hash"] is not None, "password_changed_at": u["password_changed_at"],
            "profile": {"language": p["language"], "country": p["country"], "state": p["state"], "district": p["district"], "farming_role": p["farming_role"],
                        "farming_role_label": FARMING_ROLES.get(p["farming_role"]), "preferred_crops": crops, "has_photo": bool(p["photo_file"])},
            "preferences": {"theme": pr["theme"], "notifications": bool(pr["notifications"]), "retain_images": bool(pr["retain_images"]), "language": p["language"]},
            "profile_completion": completion,
        }

    @staticmethod
    def _completion(u, p, crops):
        steps = [("Full name", True), ("Email address", u["email"] is not None), ("Preferred language", bool(p["language"])), ("Farming role", bool(p["farming_role"])),
                 ("Country", bool(p["country"])), ("State / region", bool(p["state"])), ("Preferred crops", bool(crops)), ("Profile photo", bool(p["photo_file"]))]
        done = sum(1 for _, ok in steps if ok)
        return {"percent": round(100 * done / len(steps)), "done": done, "total": len(steps), "missing": [name for name, ok in steps if not ok]}

    # ------------------------------------------------------------------ updates
    def update_profile(self, user_id, data):
        fields = self.validate_profile_input(data)
        now = time.time()
        with self.db.tx() as c:
            if "full_name" in fields:
                c.execute("UPDATE users SET full_name=?, updated_at=? WHERE id=?", (fields["full_name"], now, user_id))
            cols = [k for k in ("language", "country", "state", "district", "farming_role") if k in fields]
            if cols:
                c.execute("UPDATE user_profiles SET " + ", ".join(f"{k}=?" for k in cols) + ", updated_at=? WHERE user_id=?", (*[fields[k] for k in cols], now, user_id))
            if "preferred_crops" in fields:
                c.execute("DELETE FROM user_preferred_crops WHERE user_id=?", (user_id,))
                for crop in fields["preferred_crops"]:
                    c.execute("INSERT INTO user_preferred_crops (user_id, crop) VALUES (?,?)", (user_id, crop))
            c.execute("UPDATE users SET updated_at=? WHERE id=?", (now, user_id))
        return sorted(fields)

    def update_preferences(self, user_id, data):
        sets, vals = [], []
        if "theme" in data:
            if data["theme"] not in THEMES:
                raise UserError("invalid_theme", "Theme must be system, light or dark.")
            sets.append("theme=?"), vals.append(data["theme"])
        for key in ("notifications", "retain_images"):
            if key in data:
                if not isinstance(data[key], bool):
                    raise UserError("invalid_value", f"'{key}' must be true or false.")
                sets.append(f"{key}=?"), vals.append(int(data[key]))
        language = None
        if "language" in data:
            if data["language"] not in LANGUAGES:
                raise UserError("invalid_language", "Choose one of the listed languages.")
            language = data["language"]
        now = time.time()
        with self.db.tx() as c:
            if sets:
                c.execute("UPDATE user_preferences SET " + ", ".join(sets) + ", updated_at=? WHERE user_id=?", (*vals, now, user_id))
            if language:
                c.execute("UPDATE user_profiles SET language=?, updated_at=? WHERE user_id=?", (language, now, user_id))
        return sorted(k for k in data if k in ("theme", "notifications", "retain_images", "language"))

    def retains_images(self, user_id):
        r = self.db.one("SELECT retain_images FROM user_preferences WHERE user_id=?", (user_id,))
        return bool(r and r["retain_images"])

    # ------------------------------------------------------------------ profile photo
    def set_photo(self, user_id, stream):
        data = stream.read(MAX_AVATAR_BYTES + 1)
        if len(data) > MAX_AVATAR_BYTES:
            raise UserError("photo_too_large", "The photo must be 2 MB or smaller.", 413)
        try:
            Image.MAX_IMAGE_PIXELS = 40_000_000
            img = Image.open(io.BytesIO(data))
            if img.format not in ("JPEG", "PNG", "WEBP"):
                raise UserError("invalid_photo", "Use a JPEG, PNG or WebP photo.")
            img = ImageOps.exif_transpose(img).convert("RGB")
        except UserError:
            raise
        except Exception:  # noqa: BLE001
            raise UserError("invalid_photo", "That file is not a readable image.") from None
        img = ImageOps.fit(img, (AVATAR_PX, AVATAR_PX), Image.LANCZOS)          # re-encoded square: metadata (EXIF / GPS) is dropped
        self.avatar_dir.mkdir(parents=True, exist_ok=True)
        name = f"{uuid.uuid4().hex}.jpg"
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=88)
        (self.avatar_dir / name).write_bytes(buf.getvalue())
        with self.db.tx() as c:
            old = c.execute("SELECT photo_file FROM user_profiles WHERE user_id=?", (user_id,)).fetchone()
            c.execute("UPDATE user_profiles SET photo_file=?, updated_at=? WHERE user_id=?", (name, time.time(), user_id))
        if old and old["photo_file"]:
            self._unlink(self.avatar_dir / old["photo_file"])

    def remove_photo(self, user_id):
        with self.db.tx() as c:
            old = c.execute("SELECT photo_file FROM user_profiles WHERE user_id=?", (user_id,)).fetchone()
            c.execute("UPDATE user_profiles SET photo_file=NULL, updated_at=? WHERE user_id=?", (time.time(), user_id))
        if old and old["photo_file"]:
            self._unlink(self.avatar_dir / old["photo_file"])

    def photo_path(self, user_id):
        r = self.db.one("SELECT photo_file FROM user_profiles WHERE user_id=?", (user_id,))
        if r and r["photo_file"] and re.fullmatch(r"[0-9a-f]{32}\.jpg", r["photo_file"]):
            p = self.avatar_dir / r["photo_file"]
            return p if p.is_file() else None
        return None

    @staticmethod
    def _unlink(path):
        try:
            Path(path).unlink()
        except OSError:
            pass

    # ------------------------------------------------------------------ deletion
    def delete(self, user_id):
        """Permanently deletes the account and everything it owns (rows via ON DELETE CASCADE, files explicitly). Returns counts for the audit record."""
        with self.db.tx() as c:
            u = c.execute("SELECT id FROM users WHERE id=?", (user_id,)).fetchone()
            if u is None:
                return None
            counts = {t: c.execute(f"SELECT COUNT(*) FROM {t} WHERE user_id=?", (user_id,)).fetchone()[0]
                      for t in ("user_predictions", "conversations", "user_activity", "auth_sessions")}
            photo = c.execute("SELECT photo_file FROM user_profiles WHERE user_id=?", (user_id,)).fetchone()
            images = [r["image_file"] for r in c.execute("SELECT image_file FROM user_predictions WHERE user_id=? AND image_file IS NOT NULL", (user_id,))]
            c.execute("DELETE FROM users WHERE id=?", (user_id,))
        if photo and photo["photo_file"]:
            self._unlink(self.avatar_dir / photo["photo_file"])
        for name in images:
            self._unlink(self.images_dir / name)
        counts["files_removed"] = len(images) + (1 if photo and photo["photo_file"] else 0)
        return counts

    # ------------------------------------------------------------------ export (data portability)
    def export(self, user_id):
        out = {"exported_at": time.time(), "account": self.serialize(user_id)}
        with self.db.read() as c:
            out["predictions"] = [{"id": r["id"], "created_at": r["created_at"], "crop": r["crop"], "disease": r["disease"], "tier": r["tier"], "status": r["status"],
                                   "fused_confidence": r["fused_confidence"], "processing_ms": r["processing_ms"], "image_retained": r["image_file"] is not None,
                                   "model_scores": json.loads(r["model_scores_json"])}
                                  for r in c.execute("SELECT * FROM user_predictions WHERE user_id=? ORDER BY created_at", (user_id,))]
            convs = c.execute("SELECT * FROM conversations WHERE user_id=? ORDER BY created_at", (user_id,)).fetchall()
            out["conversations"] = [{"id": cv["id"], "title": cv["title"], "created_at": cv["created_at"], "messages": [
                {"sender": m["sender"], "text": m["text"], "at": m["created_at"], "sources": json.loads(m["sources_json"]) if m["sources_json"] else None}
                for m in c.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (cv["id"],))]} for cv in convs]
            out["ai_consent"] = [{"scope": r["scope"], "version": r["version"], "granted_at": r["granted_at"], "revoked_at": r["revoked_at"]}
                                 for r in c.execute("SELECT * FROM ai_consents WHERE user_id=?", (user_id,))]
            out["ai_visual_assessments"] = [{"detection_id": r["prediction_id"], "created_at": r["created_at"], "model": r["model"], "assessment": json.loads(r["assessment_json"]),
                                             "comparison": json.loads(r["comparison_json"])}          # text only: no photograph is ever stored with it
                                            for r in c.execute("SELECT * FROM ai_vision_reports WHERE user_id=? ORDER BY created_at", (user_id,))]
            out["activity"] = [{"event": r["event_type"], "at": r["created_at"], "details": json.loads(r["details_json"] or "{}")}
                               for r in c.execute("SELECT * FROM user_activity WHERE user_id=? ORDER BY created_at", (user_id,))]
        return out
