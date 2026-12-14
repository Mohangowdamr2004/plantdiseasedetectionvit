"""
Server-side sessions.

The browser holds one opaque, random, 256-bit value in an HttpOnly cookie; the database holds only its SHA-256, so a database leak does not yield usable sessions.
  * two lifetimes. A normal sign-in lasts until the browser closes (a session cookie) and in any case at most SESSION_ABSOLUTE_SECONDS (default 12 h) with a sliding idle
    timeout of SESSION_IDLE_SECONDS (default 2 h). "Remember me" sets a persistent cookie and the longer REMEMBER_ABSOLUTE_SECONDS (30 days) / REMEMBER_IDLE_SECONDS (7 days);
  * the cookie value is ROTATED every SESSION_ROTATE_SECONDS (default 15 min) while the session is in use; the previous value stays valid for 60 s so parallel requests
    do not fail, then it is dead (a stolen older value is useless);
  * logout revokes the row; a suspended user's sessions stop working at once.
"""

import time
import uuid

from backend.auth.security import new_token, sha256_hex

GRACE_SECONDS = 60


class SessionService:
    def __init__(self, db, keys, cfg):
        self.db, self.keys, self.cfg = db, keys, cfg

    def _c(self, name, default):
        return int(self.cfg.get(name, default))

    def _lifetimes(self, persistent):
        """(absolute, idle) seconds for a normal or a 'remember me' session."""
        if persistent:
            return self._c("REMEMBER_ABSOLUTE_SECONDS", 30 * 86400), self._c("REMEMBER_IDLE_SECONDS", 7 * 86400)
        return self._c("SESSION_ABSOLUTE_SECONDS", 12 * 3600), self._c("SESSION_IDLE_SECONDS", 2 * 3600)

    def create(self, user_id, persistent=False, user_agent=None, conn=None):
        now, token, sid = time.time(), new_token(), uuid.uuid4().hex
        absolute, idle = self._lifetimes(persistent)
        row = (sid, user_id, sha256_hex(token), now, now, now, now + absolute, now + idle, "password", int(bool(persistent)), (user_agent or "")[:200])
        sql = ("INSERT INTO auth_sessions (id, user_id, token_hash, created_at, last_seen_at, rotated_at, expires_at, idle_expires_at, auth_method, persistent, user_agent) "
               "VALUES (?,?,?,?,?,?,?,?,?,?,?)")
        if conn is not None:
            conn.execute(sql, row)
        else:
            with self.db.tx() as c:
                c.execute(sql, row)
        return token, sid, now + absolute

    def resolve(self, token):
        """Returns (session_dict, user_dict, new_token_or_None) or None. Rotation / sliding expiry are applied here."""
        if not token or len(token) > 200:
            return None
        h, now = sha256_hex(token), time.time()
        with self.db.tx() as c:
            s = c.execute("SELECT * FROM auth_sessions WHERE token_hash=?", (h,)).fetchone()
            via_prev = False
            if s is None:
                s = c.execute("SELECT * FROM auth_sessions WHERE prev_token_hash=? AND prev_valid_until>?", (h, now)).fetchone()
                via_prev = s is not None
            if s is None or s["revoked_at"] is not None or s["expires_at"] <= now or s["idle_expires_at"] <= now:
                return None
            user = c.execute("SELECT * FROM users WHERE id=?", (s["user_id"],)).fetchone()
            if user is None:
                return None
            new = None
            fields = {}
            if now - s["last_seen_at"] >= 30:                      # sliding idle window, written at most every 30 s
                fields["last_seen_at"] = now
                fields["idle_expires_at"] = min(now + self._lifetimes(s["persistent"])[1], s["expires_at"])
            if not via_prev and now - s["rotated_at"] >= self._c("SESSION_ROTATE_SECONDS", 900):
                new = new_token()
                fields.update(prev_token_hash=h, prev_valid_until=now + GRACE_SECONDS, token_hash=sha256_hex(new), rotated_at=now)
            if fields:
                c.execute("UPDATE auth_sessions SET " + ", ".join(f"{k}=?" for k in fields) + " WHERE id=?", (*fields.values(), s["id"]))
            return dict(s), dict(user), new

    def rotate_now(self, session_id):
        new, now = new_token(), time.time()
        with self.db.tx() as c:
            s = c.execute("SELECT token_hash, persistent, expires_at FROM auth_sessions WHERE id=? AND revoked_at IS NULL", (session_id,)).fetchone()
            if s is None:
                return None
            c.execute("UPDATE auth_sessions SET prev_token_hash=?, prev_valid_until=?, token_hash=?, rotated_at=?, last_seen_at=?, idle_expires_at=? WHERE id=?",
                      (s["token_hash"], now + GRACE_SECONDS, sha256_hex(new), now, now, min(now + self._lifetimes(s["persistent"])[1], s["expires_at"]), session_id))
        return new

    def revoke(self, session_id, user_id=None):
        with self.db.tx() as c:
            if user_id is None:
                return c.execute("UPDATE auth_sessions SET revoked_at=? WHERE id=? AND revoked_at IS NULL", (time.time(), session_id)).rowcount
            return c.execute("UPDATE auth_sessions SET revoked_at=? WHERE id=? AND user_id=? AND revoked_at IS NULL", (time.time(), session_id, user_id)).rowcount

    def revoke_all(self, user_id, except_session=None):
        with self.db.tx() as c:
            return c.execute("UPDATE auth_sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL AND id!=?", (time.time(), user_id, except_session or "")).rowcount

    def list_for_user(self, user_id):
        now = time.time()
        with self.db.read() as c:
            rows = c.execute("SELECT id, created_at, last_seen_at, persistent, user_agent, expires_at FROM auth_sessions "
                             "WHERE user_id=? AND revoked_at IS NULL AND expires_at>? AND idle_expires_at>? ORDER BY last_seen_at DESC", (user_id, now, now)).fetchall()
        return [dict(r) for r in rows]

    def purge(self):
        now = time.time()
        with self.db.tx() as c:
            return c.execute("DELETE FROM auth_sessions WHERE expires_at<? OR idle_expires_at<? OR (revoked_at IS NOT NULL AND revoked_at<?)", (now, now - 7 * 86400, now - 7 * 86400)).rowcount
