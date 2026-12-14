"""
Migration runner.

    python -m backend.db.migrate status [--db PATH]
    python -m backend.db.migrate up     [--db PATH]

Migrations are numbered SQL files in backend/db/migrations/ (0001_name.sql, 0002_name.sql ...). Each file is applied inside ONE transaction together with its
bookkeeping row in `schema_migrations`, so a failing migration leaves the database exactly as it was. The SHA-256 of each applied file is recorded; if an applied
file is edited afterwards the runner refuses to continue (history must be changed with a NEW migration, never by editing an old one).

Before applying anything to a database that already holds data, the runner takes a consistent snapshot with SQLite's online-backup API (see backup.py).
"""

import argparse
import hashlib
import re
import sqlite3
import sys
import time
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
NAME_RE = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")


class MigrationError(RuntimeError):
    pass


def discover(directory=MIGRATIONS_DIR):
    found = []
    for p in sorted(Path(directory).glob("*.sql")):
        m = NAME_RE.match(p.name)
        if not m:
            raise MigrationError(f"bad migration file name: {p.name} (expected 0001_name.sql)")
        text = p.read_text(encoding="utf-8")
        found.append({"version": m.group(1), "name": m.group(2), "file": p, "sql": text, "checksum": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                      "foreign_keys_off": _directive(text, "foreign_keys") == "off"})
    versions = [f["version"] for f in found]
    if len(set(versions)) != len(versions):
        raise MigrationError("duplicate migration version numbers")
    return found


def _directive(sql, name):
    """Value of a leading `-- migrate: name=value` comment (only the header comment block is read), else None. Used for `foreign_keys=off`: the table-rebuild
    procedure SQLite documents for changing a constraint needs foreign keys OFF while tables are dropped and renamed (they cannot be toggled inside a transaction)."""
    for line in sql.splitlines():
        s = line.strip()
        if not s.startswith("--"):
            break
        m = re.match(r"--\s*migrate:\s*" + re.escape(name) + r"\s*=\s*([a-z]+)\s*$", s, re.I)
        if m:
            return m.group(1).lower()
    return None


def _statements(sql):
    """Splits a script into complete statements (handles triggers / strings containing ';')."""
    buf = ""
    for line in sql.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            stmt = buf.strip()
            buf = ""
            if stmt and not all(l.strip().startswith("--") or not l.strip() for l in stmt.splitlines()):
                yield stmt
    if buf.strip() and not all(l.strip().startswith("--") or not l.strip() for l in buf.strip().splitlines()):
        raise MigrationError("incomplete SQL statement at the end of a migration file")


def _connect(path):
    conn = sqlite3.connect(path, timeout=15, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=15000")
    return conn


def _ensure_table(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, name TEXT NOT NULL, checksum TEXT NOT NULL, applied_at REAL NOT NULL)")


def status(db_path, directory=MIGRATIONS_DIR):
    conn = _connect(db_path)
    try:
        _ensure_table(conn)
        applied = {r["version"]: dict(r) for r in conn.execute("SELECT * FROM schema_migrations ORDER BY version")}
    finally:
        conn.close()
    out = []
    for m in discover(directory):
        a = applied.get(m["version"])
        out.append({"version": m["version"], "name": m["name"], "applied": bool(a), "applied_at": a["applied_at"] if a else None,
                    "checksum_ok": (a["checksum"] == m["checksum"]) if a else None})
    return out


def migrate(db_path, directory=MIGRATIONS_DIR, backup_dir=None, log=print):
    """Applies every pending migration. Returns the list of versions applied."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    migrations = discover(directory)
    conn = _connect(db_path)
    applied_now = []
    try:
        _ensure_table(conn)
        applied = {r["version"]: dict(r) for r in conn.execute("SELECT * FROM schema_migrations")}
        for m in migrations:
            a = applied.get(m["version"])
            if a and a["checksum"] != m["checksum"]:
                raise MigrationError(f"migration {m['version']}_{m['name']} was modified after it was applied (checksum mismatch); add a new migration instead")
        pending = [m for m in migrations if m["version"] not in applied]
        if not pending:
            return applied_now
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name!='schema_migrations'")]
        has_data = any(conn.execute(f'SELECT 1 FROM "{t}" LIMIT 1').fetchone() for t in tables)
        if has_data:
            from backend.db.backup import snapshot
            snap = snapshot(db_path, backup_dir or db_path.parent / "db_backups", label="pre_migration")
            log(f"[db] pre-migration snapshot: {snap}")
        for m in pending:
            if m["foreign_keys_off"]:
                conn.execute("PRAGMA foreign_keys=OFF")                  # a no-op inside a transaction, so it is set before BEGIN
            conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in _statements(m["sql"]):
                    conn.execute(stmt)
                conn.execute("INSERT INTO schema_migrations (version, name, checksum, applied_at) VALUES (?,?,?,?)", (m["version"], m["name"], m["checksum"], time.time()))
                if m["foreign_keys_off"]:                               # with enforcement off, prove the rebuilt schema is consistent BEFORE committing
                    broken = conn.execute("PRAGMA foreign_key_check").fetchall()
                    if broken:
                        raise MigrationError(f"migration {m['version']}_{m['name']} would leave {len(broken)} foreign-key violation(s); rolled back")
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            finally:
                if m["foreign_keys_off"]:
                    conn.execute("PRAGMA foreign_keys=ON")
            applied_now.append(m["version"])
            log(f"[db] applied {m['version']}_{m['name']}")
        fk = conn.execute("PRAGMA foreign_key_check").fetchall()
        if fk:
            raise MigrationError(f"foreign-key violations after migration: {len(fk)}")
    finally:
        conn.close()
    return applied_now


def main(argv=None):
    ap = argparse.ArgumentParser(description="Plantify database migrations")
    ap.add_argument("command", choices=["status", "up"])
    ap.add_argument("--db", default=None, help="database file (default: the configured application database)")
    args = ap.parse_args(argv)
    from backend.config import Config
    db = Path(args.db) if args.db else Path(Config.APP_DB or Config.HISTORY_DB)
    if args.command == "status":
        for r in status(db):
            print(f"{r['version']}_{r['name']}: {'applied' if r['applied'] else 'PENDING'}" + ("" if r["checksum_ok"] in (None, True) else "  CHECKSUM MISMATCH"))
        return 0
    done = migrate(db)
    print("applied:", ", ".join(done) if done else "nothing (up to date)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
