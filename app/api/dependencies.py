"""Shared FastAPI dependencies: who is calling, what they may do, and may they call now.

Dependencies run BEFORE the endpoint. This matters for streaming endpoints: once a stream
has started, the HTTP status is already 200 and cannot become 401, 403, 429 or 503 any
more. So every check that should give a proper error status happens here.

Order of checks for a chat request:
    1. signed in?            401  (get_current_user: a valid login token)
    2. allowed?              403  (require_role, for admin endpoints)
    3. under the rate limit? 429  (chat_rate_limit: the user's token bucket)
    4. assistant available?  503  (get_agent_graph)
"""

from collections.abc import Callable
from typing import Annotated

import structlog
from fastapi import Depends, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langgraph.graph.state import CompiledStateGraph

from app.auth.rbac import Role
from app.auth.security import user_from_token
from app.auth.users import User
from app.core.config import Settings, get_settings
from app.core.exceptions import AssistantUnavailableError, AuthenticationError, AuthorizationError, RateLimitExceededError
from app.core.logging import get_logger
from app.core.rate_limit import RateLimiter

log = get_logger(__name__)

SettingsDep = Annotated[Settings, Depends(get_settings)]

# Reads "Authorization: Bearer <token>". auto_error=False: we raise our own 401 with the
# standard error body instead of FastAPI's default one. It also adds the "Authorize"
# button to the API docs at /docs.
bearer_scheme = HTTPBearer(auto_error=False, description="The access_token from POST /auth/login")


async def get_current_user(
    settings: SettingsDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> User:
    """The signed-in user, from the login token. 401 if missing, invalid or expired."""
    if credentials is None:
        raise AuthenticationError("Please sign in. Send the login token as 'Authorization: Bearer <token>'.")
    user = user_from_token(credentials.credentials, settings)
    # Every log line for the rest of this request now includes who made it.
    structlog.contextvars.bind_contextvars(user_id=user.user_id, role=user.role.value)
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def require_role(*roles: Role) -> Callable[[User], User]:
    """Dependency for endpoints only some roles may use, e.g. Depends(require_role(Role.ADMINISTRATOR))."""

    async def check(user: CurrentUser) -> User:
        if user.role not in roles:
            log.warning("endpoint_denied", required=[role.value for role in roles])
            raise AuthorizationError()
        return user

    return check


AdminUser = Annotated[User, Depends(require_role(Role.ADMINISTRATOR))]


def get_rate_limiter(request: Request, name: str, capacity: int, refill_per_second: float) -> RateLimiter:
    """One limiter per purpose ("chat", "login"), kept on the app for its whole life."""
    limiters: dict[str, RateLimiter] = request.app.state.rate_limiters
    if name not in limiters:
        limiters[name] = RateLimiter(capacity, refill_per_second)
    return limiters[name]


async def chat_rate_limit(request: Request, response: Response, user: CurrentUser, settings: SettingsDep) -> User:
    """Each chat message costs one token from the user's bucket. 429 when it is empty."""
    limiter = get_rate_limiter(request, "chat", settings.rate_limit_capacity, settings.rate_limit_refill_per_second)
    decision = limiter.check(user.user_id)
    if not decision.allowed:
        log.warning("rate_limited", limiter="chat", retry_after=decision.retry_after_seconds)
        raise RateLimitExceededError(decision.retry_after_seconds)
    # Tell well-behaved clients how much room they have left.
    response.headers["X-RateLimit-Limit"] = str(settings.rate_limit_capacity)
    response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
    return user


RateLimitedUser = Annotated[User, Depends(chat_rate_limit)]


async def login_rate_limit(request: Request, settings: SettingsDep) -> None:
    """Limits sign-in attempts per client address, to slow down password guessing."""
    limiter = get_rate_limiter(
        request, "login", settings.login_rate_limit_capacity, settings.login_rate_limit_refill_per_second
    )
    client = request.client.host if request.client else "unknown"
    decision = limiter.check(client)
    if not decision.allowed:
        log.warning("rate_limited", limiter="login", retry_after=decision.retry_after_seconds)
        raise RateLimitExceededError(
            decision.retry_after_seconds,
            f"Too many sign-in attempts. Please wait {decision.retry_after_seconds} seconds.",
        )


def get_agent_graph(request: Request) -> CompiledStateGraph:
    """The compiled agent graph created at startup. None means startup could not build it."""
    graph = getattr(request.app.state, "agent_graph", None)
    if graph is None:
        raise AssistantUnavailableError()
    return graph


AgentGraph = Annotated[CompiledStateGraph, Depends(get_agent_graph)]
