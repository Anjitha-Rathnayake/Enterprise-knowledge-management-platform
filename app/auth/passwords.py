"""Password hashing with scrypt (Python standard library, no extra dependency).

Passwords are never stored, only a hash of them:
- A random salt per password: two users with the same password get different hashes, and
  precomputed tables of common passwords are useless.
- scrypt is slow and memory-hungry on purpose, so guessing passwords from a stolen hash is
  expensive. Plain SHA-256 would be far too fast for passwords.
- Checking uses a constant-time comparison, so response time does not reveal how many
  characters of a guess were right.

Stored format (all parameters are kept with the hash, so they can be raised later):
    scrypt$<n>$<r>$<p>$<salt, base64>$<hash, base64>
"""

import base64
import hashlib
import hmac
import secrets

# Cost parameters: about 16 MB of memory and ~50 ms per check on a laptop.
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SALT_BYTES = 16
HASH_BYTES = 32


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=HASH_BYTES, maxmem=64 * 1024 * 1024)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(SALT_BYTES)
    digest = _scrypt(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    """True if the password matches the stored hash. A malformed hash never matches."""
    try:
        scheme, n, r, p, salt, expected = stored.split("$")
        if scheme != "scrypt":
            return False
        actual = _scrypt(password, base64.b64decode(salt), int(n), int(r), int(p))
        return hmac.compare_digest(actual, base64.b64decode(expected))
    except (ValueError, TypeError):
        return False


if __name__ == "__main__":
    # Make a hash for a new demo user:  python -m app.auth.passwords
    import getpass

    print(hash_password(getpass.getpass("Password: ")))
