"""User activity timeline (user-visible, deleted with the account) and the security audit log (operator-visible, holds no contact data)."""

import json
import re
import time

EVENTS = {
    "registration": "Account created", "login": "Signed in", "logout": "Signed out", "profile_update": "Profile updated", "photo_update": "Profile photo changed",
    "settings_update": "Settings changed", "password_change": "Password changed", "identity_update": "Username or email changed", "prediction_completed": "Prediction completed", "prediction_failed": "Prediction failed", "assistant_conversation": "Assistant conversation started",
    "assistant_message": "Assistant question asked", "history_access": "History opened", "history_delete": "History entry removed", "conversation_delete": "Conversation deleted",
    "data_export": "Data exported", "session_revoked": "Other sessions signed out",
    "ai_image_consent": "AI photo-analysis consent changed", "ai_image_analysis": "AI visual assessment requested",
}
_FORBIDDEN_KEY = re.compile(r"(pass|hash|code|token|secret|cookie|session|csrf|email|username)", re.I)


def _clean(details):
    """Defence in depth: a detail whose KEY looks like a credential or a contact is dropped before it can reach the database."""
    out = {}
    for k, v in (details or {}).items():
        if _FORBIDDEN_KEY.search(str(k)):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[str(k)[:40]] = v[:200] if isinstance(v, str) else v
    return out


class Activity:
    def __init__(self, db):
        self.db = db

    def record(self, user_id, event, details=None, conn=None):
        if event not in EVENTS:
            raise ValueError(f"unknown activity event: {event}")
        row = (user_id, event, time.time(), json.dumps(_clean(details)))
        sql = "INSERT INTO user_activity (user_id, event_type, created_at, details_json) VALUES (?,?,?,?)"
        if conn is not None:
            conn.execute(sql, row)
        else:
            with self.db.tx() as c:
                c.execute(sql, row)

    def list(self, user_id, limit=30, offset=0):
        with self.db.read() as c:
            rows = c.execute("SELECT id, event_type, created_at, details_json FROM user_activity WHERE user_id=? ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                             (user_id, limit, offset)).fetchall()
            total = c.execute("SELECT COUNT(*) FROM user_activity WHERE user_id=?", (user_id,)).fetchone()[0]
        return [{"id": r["id"], "event": r["event_type"], "label": EVENTS.get(r["event_type"], r["event_type"]), "at": r["created_at"],
                 "details": json.loads(r["details_json"] or "{}")} for r in rows], total


class Audit:
    def __init__(self, db):
        self.db = db

    def log(self, action, outcome="ok", actor=None, target_type=None, target_id=None, ip_key=None, details=None):
        with self.db.tx() as c:
            c.execute("INSERT INTO audit_log (at, actor_user_id, action, target_type, target_id, outcome, ip_key, details_json) VALUES (?,?,?,?,?,?,?,?)",
                      (time.time(), actor, action, target_type, target_id, outcome, ip_key, json.dumps(_clean(details))))

    def recent(self, limit=100, offset=0, action=None):
        q, a = "SELECT id, at, actor_user_id, action, target_type, target_id, outcome, details_json FROM audit_log", []
        if action:
            q, a = q + " WHERE action=?", [action]
        with self.db.read() as c:
            rows = c.execute(q + " ORDER BY at DESC, id DESC LIMIT ? OFFSET ?", (*a, limit, offset)).fetchall()
        return [{"id": r["id"], "at": r["at"], "actor": r["actor_user_id"], "action": r["action"], "target_type": r["target_type"], "target_id": r["target_id"],
                 "outcome": r["outcome"], "details": json.loads(r["details_json"] or "{}")} for r in rows]
