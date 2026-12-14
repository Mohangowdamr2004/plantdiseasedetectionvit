"""
Database backup and retention (the backup strategy described in docs/V7_DATABASE_ARCHITECTURE.md).

    python -m backend.db.backup [--db PATH] [--dir PATH] [--keep N]   consistent online snapshot (SQLite backup API), keeps the newest N (default 14)
    python -m backend.db.backup --restore SNAPSHOT [--db PATH]        restores a snapshot over the database (the stack must be stopped)

Snapshots are written with the SQLite online-backup API, so they are consistent even while the application is running. They contain personal data (contacts, history):
store them with the same protection as the live database and delete them on the same schedule (14 snapshots by default).
"""

import argparse
import re
import shutil
import sqlite3
import sys
import time
from pathlib import Path


def snapshot(db_path, backup_dir, label="manual", keep=14):
    db_path, backup_dir = Path(db_path), Path(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_-]", "", label)[:30] or "manual"
    dest = backup_dir / f"{db_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}-{safe}.db"
    n = 1
    while dest.exists():
        dest = backup_dir / f"{db_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}-{safe}-{n}.db"
        n += 1
    src = sqlite3.connect(db_path, timeout=15)
    out = sqlite3.connect(dest)
    try:
        src.backup(out)
    finally:
        out.close()
        src.close()
    snaps = sorted(backup_dir.glob(f"{db_path.stem}-*.db"), key=lambda p: p.stat().st_mtime)
    for old in snaps[:-keep] if keep > 0 else []:
        try:
            old.unlink()
        except OSError:
            pass
    return dest


def restore(snapshot_path, db_path):
    snapshot_path, db_path = Path(snapshot_path), Path(db_path)
    conn = sqlite3.connect(snapshot_path)
    try:
        ok = conn.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        conn.close()
    if ok != "ok":
        raise RuntimeError(f"snapshot failed its integrity check: {ok}")
    for suffix in ("-wal", "-shm"):
        p = Path(str(db_path) + suffix)
        if p.exists():
            p.unlink()
    shutil.copy2(snapshot_path, db_path)
    return db_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--keep", type=int, default=14)
    ap.add_argument("--restore", default=None)
    args = ap.parse_args(argv)
    from backend.config import Config
    db = Path(args.db) if args.db else Path(Config.APP_DB or Config.HISTORY_DB)
    if args.restore:
        print("restored:", restore(args.restore, db))
        return 0
    print("snapshot:", snapshot(db, args.dir or db.parent / "db_backups", keep=args.keep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
