"""
Operator command line for accounts. This is also the ONLY account-recovery path: Plantify sends no e-mail, so a user who forgot the password, or an account left over
from the one-time-code era (it has no password yet), is helped by an administrator running `set-password` after checking the person's identity out of band.

    python -m backend.auth.cli make-admin   --username asha            (or --email you@example.com)   promotes an EXISTING account
    python -m backend.auth.cli revoke-admin --username asha
    python -m backend.auth.cli set-password --username asha            asks for the new password (hidden, twice); signs the account out everywhere
    python -m backend.auth.cli legacy-accounts                         accounts that cannot sign in yet: no password / no e-mail address (ids and dates only)
    python -m backend.auth.cli attach-email --user-id ID --email x@y.z --yes-owner-verified   gives an account without an address one (suspended legacy phone-only accounts)
    python -m backend.auth.cli purge-legacy --yes                      permanently deletes accounts that have no e-mail address and everything they own
    python -m backend.auth.cli purge                                   run the retention sweep now
    python -m backend.auth.cli stats                                   counts only (no personal data)

Every promotion and every password reset is written to the audit log (never the password).
"""

import argparse
import getpass
import sys
import time
from pathlib import Path

from backend.auth.activity import Audit
from backend.auth.identity import InvalidIdentity, normalize_email, normalize_username, validate_password
from backend.auth.passwords import PasswordService
from backend.db import Database
from backend.db.migrate import migrate


def _db(args):
    from backend.config import Config
    path = Path(args.db) if args.db else Path(Config.APP_DB or Config.HISTORY_DB)
    migrate(path, log=lambda m: None)
    return Database(path)


def _find(db, args):
    """The account named by --username / --email / --user-id, or None (after printing why)."""
    try:
        if args.username:
            return db.one("SELECT id, full_name, username, email FROM users WHERE username=?", (normalize_username(args.username),))
        if args.email:
            return db.one("SELECT id, full_name, username, email FROM users WHERE email=?", (normalize_email(args.email),))
        if args.user_id:
            return db.one("SELECT id, full_name, username, email FROM users WHERE id=?", (args.user_id,))
    except InvalidIdentity as exc:
        print("error:", exc)
        return None
    print("error: give --username, --email or --user-id")
    return None


def set_password(db, user, password, hasher=None):
    """Sets a new password for `user` (a row with id / username / email), signs the account out everywhere and audits it. Raises InvalidIdentity for a weak password."""
    validate_password(password, user["username"], user["email"])
    if hasher is None:
        from backend.config import Config
        hasher = PasswordService(Config.PASSWORD_TIME_COST, Config.PASSWORD_MEMORY_KIB, Config.PASSWORD_PARALLELISM)
    now = time.time()
    with db.tx() as c:
        c.execute("UPDATE users SET password_hash=?, password_changed_at=?, updated_at=? WHERE id=?", (hasher.hash(password), now, now, user["id"]))
        c.execute("UPDATE auth_sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL", (now, user["id"]))
    Audit(db).log("cli_set_password", "ok", target_type="user", target_id=user["id"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Plantify account administration")
    ap.add_argument("command", choices=["make-admin", "revoke-admin", "set-password", "purge", "stats", "legacy-accounts", "attach-email", "purge-legacy"])
    ap.add_argument("--username")
    ap.add_argument("--email")
    ap.add_argument("--user-id")
    ap.add_argument("--db")
    ap.add_argument("--yes-owner-verified", action="store_true", help="attach-email only: confirms you verified out of band that the address belongs to this account's owner")
    ap.add_argument("--yes", action="store_true", help="purge-legacy only: confirms the permanent deletion")
    args = ap.parse_args(argv)
    db = _db(args)
    if args.command == "stats":
        with db.read() as c:
            for t in ("users", "auth_sessions", "user_predictions", "conversations", "messages", "user_activity", "audit_log"):
                print(f"{t}: {c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]}")
        return 0
    if args.command == "purge":
        now = time.time()
        with db.tx() as c:
            n = [c.execute("DELETE FROM auth_sessions WHERE expires_at<? OR idle_expires_at<?", (now, now - 7 * 86400)).rowcount,
                 c.execute("DELETE FROM rate_limit_events WHERE ts<?", (now - 2 * 86400,)).rowcount]
        print("purged: sessions", n[0], "rate events", n[1])
        return 0
    if args.command == "legacy-accounts":
        no_pw = db.all("SELECT id, created_at FROM users WHERE password_hash IS NULL AND email IS NOT NULL ORDER BY created_at")
        no_mail = db.all("SELECT id, created_at FROM users WHERE email IS NULL ORDER BY created_at")
        print(f"accounts without a password (cannot sign in until `set-password` is run): {len(no_pw)}")
        for r in no_pw:
            print(f"  {r['id']}  created {time.strftime('%Y-%m-%d', time.gmtime(r['created_at']))}")
        print(f"suspended accounts without an e-mail address (see attach-email / purge-legacy): {len(no_mail)}")
        for r in no_mail:
            print(f"  {r['id']}  created {time.strftime('%Y-%m-%d', time.gmtime(r['created_at']))}")
        return 0
    if args.command == "attach-email":
        if not (args.user_id and args.email and args.yes_owner_verified):
            print("error: attach-email needs --user-id, --email and --yes-owner-verified")
            return 1
        try:
            address = normalize_email(args.email)
        except InvalidIdentity as exc:
            print("error:", exc)
            return 1
        now = time.time()
        with db.tx() as c:
            if c.execute("SELECT id FROM users WHERE id=? AND email IS NULL", (args.user_id,)).fetchone() is None:
                print("error: no account without an e-mail address with that id")
                return 1
            if c.execute("SELECT 1 FROM users WHERE email=?", (address,)).fetchone():
                print("error: that e-mail address already belongs to another account")
                return 1
            c.execute("UPDATE users SET email=?, status='active', updated_at=? WHERE id=?", (address, now, args.user_id))
        Audit(db).log("cli_attach_email", "ok", target_type="user", target_id=args.user_id)
        print("done: the account is active again. Run set-password so its owner can sign in.")
        return 0
    if args.command == "purge-legacy":
        if not args.yes:
            print("error: purge-legacy permanently deletes the accounts without an e-mail address and all their data; repeat with --yes")
            return 1
        from backend.auth.users import UserService
        from backend.config import Config
        svc = UserService(db, Path(Config.USER_FILES_DIR or db.path.parent / "user_files"), lambda: [])
        ids = [r["id"] for r in db.all("SELECT id FROM users WHERE email IS NULL")]
        for uid in ids:
            svc.delete(uid)
            Audit(db).log("cli_purge_legacy_account", "ok", target_type="user", target_id=uid)
        print(f"deleted {len(ids)} account(s)")
        return 0
    user = _find(db, args)
    if user is None:
        print("error: no such account")
        return 1
    if args.command == "set-password":
        pw = getpass.getpass("New password: ")
        if pw != getpass.getpass("Repeat the new password: "):
            print("error: the two passwords differ")
            return 1
        try:
            set_password(db, user, pw)
        except InvalidIdentity as exc:
            print("error:", exc)
            return 1
        print(f"password set for '{user['username']}'; the account is signed out everywhere. Tell its owner out of band and ask them to change it in Settings.")
        return 0
    role = "admin" if args.command == "make-admin" else "user"
    with db.tx() as c:
        c.execute("UPDATE users SET role=?, updated_at=? WHERE id=?", (role, time.time(), user["id"]))
    Audit(db).log("cli_make_admin" if role == "admin" else "cli_revoke_admin", "ok", target_type="user", target_id=user["id"])
    print(f"{user['full_name']} is now '{role}'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
