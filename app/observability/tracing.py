"""LangSmith tracing.

How tracing works here:
- LangChain and LangGraph send a trace for every LLM call, tool call and graph node to
  LangSmith automatically, once the LANGSMITH_* environment variables are set.
- Our own code that is not LangChain (hybrid retrieval) is traced with @traceable.
- run_config() attaches user, role and session to every trace. LangSmith groups traces by
  "session_id" into threads, so one conversation can be viewed as a whole.

Why configure_tracing() exists: pydantic-settings reads .env into the Settings object but
does not put the values into os.environ, and LangSmith only reads os.environ. So the values
are copied there once at startup.

Tracing never breaks a request: traces are sent in the background, and if LangSmith is
unreachable the trace is dropped and a warning is logged.
"""

import os
from collections.abc import Iterable
from typing import Any

import structlog
from langchain_core.runnables import RunnableConfig

from app.core.config import Settings
from app.core.logging import get_logger

log = get_logger(__name__)


def configure_tracing(settings: Settings) -> bool:
    """Enable LangSmith if it is switched on and has a key. Returns True if tracing is on."""
    if not settings.langsmith_tracing or settings.langsmith_api_key is None:
        os.environ["LANGSMITH_TRACING"] = "false"
        log.info("tracing_disabled", reason="LANGSMITH_TRACING is off or LANGSMITH_API_KEY is missing")
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    log.info("tracing_enabled", project=settings.langsmith_project)
    return True


def run_config(
    run_name: str,
    *,
    user_id: str | None = None,
    role: str | None = None,
    session_id: str | None = None,
    request_id: str | None = None,
    tags: Iterable[str] = (),
) -> RunnableConfig:
    """Config passed to LLM and graph calls so their traces carry who and what they were for."""
    # Default to the current HTTP request's ID (set by the request middleware), if any.
    request_id = request_id or structlog.contextvars.get_contextvars().get("request_id")
    metadata: dict[str, Any] = {
        key: value
        for key, value in {
            "user_id": user_id,
            "role": role,
            "session_id": session_id,  # LangSmith shows runs with the same session_id as one thread
            "request_id": request_id,  # same ID as in the logs and the X-Request-ID header
        }.items()
        if value is not None
    }
    all_tags = list(tags) + ([f"role:{role}"] if role else [])
    return {"run_name": run_name, "tags": all_tags, "metadata": metadata}
