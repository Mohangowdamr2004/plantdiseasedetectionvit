"""
Password hashing with Argon2id (argon2-cffi): memory-hard, salted per password, parameters stored inside each hash so they can be raised later (`needs_rehash`).

  * a plaintext password exists only in the request that carries it and in these functions; it is never stored, logged or returned;
  * `verify` never raises for a wrong password; an unknown account is checked against a decoy hash so the response time does not reveal whether it exists;
  * hashes are only ever compared by argon2 itself (constant-time).
"""

import secrets

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError


class PasswordService:
    def __init__(self, time_cost=3, memory_kib=65536, parallelism=4):
        self._hasher = PasswordHasher(time_cost=int(time_cost), memory_cost=int(memory_kib), parallelism=int(parallelism))
        self._decoy = self._hasher.hash(secrets.token_urlsafe(24))

    def hash(self, password):
        return self._hasher.hash(password)

    def verify(self, stored_hash, password):
        """True only for the right password. A missing / malformed hash or any error is simply False."""
        if not stored_hash or not isinstance(password, str):
            return False
        try:
            return bool(self._hasher.verify(stored_hash, password))
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False

    def needs_rehash(self, stored_hash):
        try:
            return self._hasher.check_needs_rehash(stored_hash)
        except InvalidHashError:
            return True

    def burn(self, password):
        """Spend the same time as a real check (used when the account does not exist, has no password or is suspended)."""
        self.verify(self._decoy, password if isinstance(password, str) else "")
        return False
