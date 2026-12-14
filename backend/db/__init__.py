"""
backend.db -- the application database (SQLite, stdlib sqlite3, parameterised queries only).

One database file holds everything user-related (accounts, sessions, predictions, assistant conversations, activity, audit log).
It is the SAME file that already held the anonymous prediction history (backend/instance/history.db), so no second database is introduced; the schema is
evolved by the numbered SQL files in backend/db/migrations/ (see migrate.py).

Every connection enables foreign keys, a busy timeout and WAL journalling. Use `Database.tx()` for a write: it opens an IMMEDIATE transaction (so two writers
cannot interleave a read-modify-write), commits on success and rolls back on any exception.
"""

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path


class Database:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._wal_set = False

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=15, isolation_level=None)   # autocommit; transactions are explicit (BEGIN IMMEDIATE)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=15000")
        if not self._wal_set:
            with self._lock:
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                except sqlite3.DatabaseError:
                    pass
                self._wal_set = True
        return conn

    @contextmanager
    def tx(self):
        """Write transaction: BEGIN IMMEDIATE ... COMMIT (ROLLBACK on error)."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    @contextmanager
    def read(self):
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    # convenience helpers for single statements
    def one(self, sql, args=()):
        with self.read() as c:
            return c.execute(sql, args).fetchone()

    def all(self, sql, args=()):
        with self.read() as c:
            return c.execute(sql, args).fetchall()
