"""
Account identity rules: usernames, e-mail addresses and the password policy. Strict on purpose: what is stored is exactly what was validated and normalised, so one
person has one username and one address, and the database constraints (migration 0004) agree with these functions.
"""

import re

EMAIL_RE = re.compile(r"^[a-z0-9._%+\-]{1,64}@[a-z0-9\-]+(\.[a-z0-9\-]+)*\.[a-z]{2,24}$")
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._\-]{2,29}$")                      # 3-30 characters, lower-case, starts with a letter or digit
RESERVED_USERNAMES = frozenset({"admin", "administrator", "root", "system", "support", "plantify", "moderator", "staff", "help", "null", "undefined", "me", "api", "login", "logout", "register"})
PASSWORD_MIN, PASSWORD_MAX = 10, 128
# the most common passwords that still satisfy a pure length rule (the full list of breached passwords is far too large to ship; this blocks the obvious ones)
COMMON_PASSWORDS = frozenset(p.lower() for p in (
    "password", "password1", "password12", "password123", "password1234", "passw0rd123", "1234567890", "12345678910", "123456789012", "qwertyuiop", "qwerty12345", "qwerty123456",
    "1q2w3e4r5t", "1qaz2wsx3edc", "iloveyou123", "welcome123", "welcome1234", "letmein1234", "adminadmin", "administrator", "admin12345", "admin123456", "changeme123",
    "abcdefghij", "abc1234567", "abcd123456", "0123456789", "9876543210", "monkey12345", "dragon12345", "football123", "baseball123", "sunshine123", "princess123",
    "trustno1234", "plantify123", "plantify1234", "plantify12345", "farmer12345", "farmer123456", "tomato12345", "potato12345", "mypassword1", "mypassword123"))


class InvalidIdentity(ValueError):
    """A username / e-mail / password that does not meet the rules. `code` is machine-readable, `field` names the form field."""

    def __init__(self, message, code="invalid_value", field=None):
        super().__init__(message)
        self.code, self.field = code, field


def normalize_email(value):
    """Trimmed, lower-case address, or InvalidIdentity. The same function serves registration, sign-in and the CLI."""
    v = (value or "").strip().lower() if isinstance(value, str) else ""
    if not v or len(v) > 254 or not EMAIL_RE.match(v) or ".." in v:
        raise InvalidIdentity("Enter a valid email address.", "invalid_email", "email")
    return v


def normalize_username(value):
    """Lower-case username of 3-30 letters, digits, '.', '_' or '-', or InvalidIdentity (case-insensitive uniqueness comes from storing it lower-case)."""
    v = (value or "").strip().lower() if isinstance(value, str) else ""
    if not USERNAME_RE.match(v) or ".." in v or v.endswith((".", "-")):
        raise InvalidIdentity("Choose a username of 3-30 characters: letters, digits, dots, hyphens or underscores, starting with a letter or digit.", "invalid_username", "username")
    if v in RESERVED_USERNAMES:
        raise InvalidIdentity("That username is reserved. Please choose another.", "invalid_username", "username")
    return v


def normalize_identifier(value):
    """What the sign-in form accepts: a username or an e-mail address (never raises: an unusable value simply matches no account)."""
    return (value or "").strip().lower() if isinstance(value, str) else ""


def is_email(identifier):
    return "@" in identifier


def validate_password(password, username=None, email=None):
    """Password strength rules (length, not a well-known password, not built from the account's own name). Returns None or raises InvalidIdentity.

    Length matters more than composition (NIST SP 800-63B), so there is no 'one capital, one symbol' rule; the minimum is 10 characters and the maximum 128
    (a bound that keeps hashing cheap for an attacker who sends huge bodies)."""
    if not isinstance(password, str) or "\x00" in password:
        raise InvalidIdentity("Enter a password.", "weak_password", "password")
    n = len(password)
    if n < PASSWORD_MIN:
        raise InvalidIdentity(f"Use at least {PASSWORD_MIN} characters.", "weak_password", "password")
    if n > PASSWORD_MAX:
        raise InvalidIdentity(f"Use at most {PASSWORD_MAX} characters.", "weak_password", "password")
    low = password.lower()
    if low in COMMON_PASSWORDS or password.isdigit() or len(set(password)) < 4 or low in ("abcdefghijklmnopqrstuvwxyz"[:n], "qwertyuiopasdfghjkl"[:n]):
        raise InvalidIdentity("That password is too easy to guess. Choose something longer or less common.", "weak_password", "password")
    for part in (username, (email or "").split("@")[0]):
        if part and len(part) >= 3 and part.lower() in low and len(low.replace(part.lower(), "")) < 6:       # little or nothing besides the account's own name
            raise InvalidIdentity("Do not build your password from your username or email.", "weak_password", "password")
    return None
