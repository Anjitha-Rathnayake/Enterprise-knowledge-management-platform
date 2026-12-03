"""Shared FastAPI dependencies: who is calling, and is the assistant available.

Dependencies run BEFORE the endpoint. This matters for streaming endpoints: once a stream
has started, the HTTP status is already 200 and cannot become 401 or 503 any more. So every
check that should give a proper error status happens here.
"""

from typing import Annotated

import structlog
from fastapi import Depends, Header, Request
from langgraph.graph.state import CompiledStateGraph

from app.auth.users import User, get_user
from app.core.config import Settings, get_settings
from app.core.exceptions import AssistantUnavailableError, AuthenticationError

SettingsDep = Annotated[Settings, Depends(get_settings)]


async def get_current_user(
    settings: SettingsDep,
    x_user_id: Annotated[str | None, Header(description="Demo user ID (temporary, see docstring).")] = None,
) -> User:
    """Identify the caller.

    TEMPORARY until the authentication step: the caller names a demo user in the X-User-Id
    header, with no password. This keeps the rest of the system (roles, per-user sessions)
    real while login is built. It is refused when APP_ENV=production.
    """
    if settings.app_env == "production":
        raise AuthenticationError("Header-based demo login is disabled in production.")
    user = get_user(x_user_id or "")
    if user is None:
        raise AuthenticationError("Unknown or missing user. Send the X-User-Id header with a demo user ID.")
    # Every log line for the rest of this request now includes who made it.
    structlog.contextvars.bind_contextvars(user_id=user.user_id, role=user.role.value)
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def get_agent_graph(request: Request) -> CompiledStateGraph:
    """The compiled agent graph created at startup. None means startup could not build it."""
    graph = getattr(request.app.state, "agent_graph", None)
    if graph is None:
        raise AssistantUnavailableError()
    return graph


AgentGraph = Annotated[CompiledStateGraph, Depends(get_agent_graph)]
