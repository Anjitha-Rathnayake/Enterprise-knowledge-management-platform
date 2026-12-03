"""Login tokens (JWT): created at sign-in, checked on every request.

A JWT is a small signed JSON document. The server signs it with JWT_SECRET; nobody without
the secret can change it (e.g. turn "viewer" into "administrator") without the signature
check failing. So the server does not need to store sessions: the token itself says who
the caller is and until when it is valid.

Claims in our tokens:
    sub    the user ID               iss  who issued it (this app)
    role   the role at sign-in       iat  issued at
    jti    unique token ID (logs)    exp  expires at (JWT_EXPIRE_MINUTES later)

On each request the role is read again from the user directory, not from the token. The
token proves WHO the caller is; WHAT they may do is always decided by the server's current
data. So a role change applies at once, and a removed user is locked out immediately.
"""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt

from app.auth.users import User, get_user
from app.core.config import Settings
from app.core.exceptions import AuthenticationError

REQUIRED_CLAIMS = ["sub", "exp", "iat", "iss"]


def create_access_token(user: User, settings: Settings, now: datetime | None = None) -> tuple[str, int]:
    """A signed token for the user, and how many seconds it is valid."""
    issued = now or datetime.now(UTC)
    lifetime = timedelta(minutes=settings.jwt_expire_minutes)
    claims: dict[str, Any] = {
        "sub": user.user_id,
        "role": user.role.value,
        "iss": settings.jwt_issuer,
        "iat": issued,
        "exp": issued + lifetime,
        "jti": uuid.uuid4().hex,
    }
    token = jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm)
    return token, int(lifetime.total_seconds())


def user_from_token(token: str, settings: Settings) -> User:
    """The user a valid token belongs to. Any problem gives the same 401 to the caller;
    the exact reason is logged only."""
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            # A fixed list of accepted algorithms: a token cannot choose "none" or another one.
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            options={"require": REQUIRED_CLAIMS},
            leeway=10,  # seconds of clock difference tolerated
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Your session has expired. Please sign in again.", details={"reason": "expired"}) from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid login token. Please sign in again.", details={"reason": type(exc).__name__}) from exc

    user = get_user(str(claims["sub"]))
    if user is None:
        raise AuthenticationError("Invalid login token. Please sign in again.", details={"reason": "unknown_user"})
    return user
