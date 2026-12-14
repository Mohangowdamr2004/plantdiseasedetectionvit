"""Keyed hashing, random tokens and the database-backed rate limiter."""

import hashlib
import hmac
import secrets
import time


class Keys:
    """All keyed hashes (identifier keys, IP keys, CSRF tokens) derive from the application secret (PLANTIFY_SECRET_KEY)."""

    def __init__(self, secret):
        self._secret = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)

    def mac(self, purpose, *parts):
        msg = "\x1f".join([purpose, *[str(p) for p in parts]]).encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def identifier_key(self, identifier):
        """Keyed hash of a sign-in identifier (username or e-mail) for the failed-login counter, so the raw value is never stored in the rate-limit table."""
        return self.mac("identifier", identifier)

    def ip_key(self, ip):
        return self.mac("ip", ip or "unknown")

    def csrf(self, session_id):
        return self.mac("csrf", session_id)[:43]


def new_token(nbytes=32):
    return secrets.token_urlsafe(nbytes)


def sha256_hex(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def safe_equal(a, b):
    return hmac.compare_digest(str(a).encode("utf-8"), str(b).encode("utf-8"))


class RateLimited(Exception):
    def __init__(self, retry_after, scope="rate"):
        super().__init__("rate limited")
        self.retry_after = max(1, int(retry_after + 0.999))
        self.scope = scope


class RateLimiter:
    """Sliding-window limiter persisted in the application database (so limits hold across restarts and across worker processes)."""

    def __init__(self, db):
        self.db = db

    def check_and_record(self, bucket, key, limit, window_seconds, now=None):
        """Records one event unless `limit` events already happened in the window. Returns (allowed, retry_after_seconds)."""
        now = time.time() if now is None else now
        since = now - window_seconds
        with self.db.tx() as c:
            rows = c.execute("SELECT ts FROM rate_limit_events WHERE bucket=? AND key=? AND ts>? ORDER BY ts", (bucket, key, since)).fetchall()
            if len(rows) >= limit:
                retry = rows[len(rows) - limit]["ts"] + window_seconds - now
                return False, max(1.0, retry)
            c.execute("INSERT INTO rate_limit_events (bucket, key, ts) VALUES (?,?,?)", (bucket, key, now))
            return True, 0.0

    def blocked(self, bucket, key, limit, window_seconds, now=None):
        """(True, retry_after) when `limit` events already happened in the window. Does NOT record anything (used to check before a password is verified)."""
        now = time.time() if now is None else now
        with self.db.read() as c:
            rows = c.execute("SELECT ts FROM rate_limit_events WHERE bucket=? AND key=? AND ts>? ORDER BY ts", (bucket, key, now - window_seconds)).fetchall()
        if len(rows) >= limit:
            return True, max(1.0, rows[len(rows) - limit]["ts"] + window_seconds - now)
        return False, 0.0

    def record(self, bucket, key, now=None):
        with self.db.tx() as c:
            c.execute("INSERT INTO rate_limit_events (bucket, key, ts) VALUES (?,?,?)", (bucket, key, time.time() if now is None else now))

    def enforce(self, bucket, key, limit, window_seconds):
        ok, retry = self.check_and_record(bucket, key, limit, window_seconds)
        if not ok:
            raise RateLimited(retry, bucket)

    def purge(self, older_than_seconds=86400 * 2):
        with self.db.tx() as c:
            return c.execute("DELETE FROM rate_limit_events WHERE ts<?", (time.time() - older_than_seconds,)).rowcount
