"""Chat endpoints.

POST /chat/stream          Server-Sent Events: the answer and the agents' activity, live.
POST /chat                 The same turn as one JSON response (for simple clients and tests).
GET  /chat/sessions/{id}   The messages of one of the caller's conversations.
GET  /chat/me              Who the caller is (user, role).

Streamed event types, in order:
    session          {session_id}                    always first
    activity         {type, node, time, ...}         agent events (plan, tool calls, retrieval...)
    node_completed   {node}                          a LangGraph node finished
    token            {text}                          a piece of the answer
    final            {answer, citations, sources, intent, retrieval}
    error            {code, message, request_id}     only if something failed
    done             {}                              always last

Error handling in the stream: when streaming starts the HTTP status (200) has already been
sent, so failures after that are reported as an "error" event, followed by "done". Checks
that need a real status code (login, assistant available, valid request) run before
streaming starts, as dependencies and request validation.
"""

import asyncio
import uuid
from collections.abc import AsyncIterable
from typing import Annotated

from fastapi import APIRouter, Path
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.agents.runner import load_history, run_chat_turn
from app.agents.state import AgentContext
from app.api.dependencies import AgentGraph, CurrentUser, SettingsDep
from app.api.schemas import SESSION_ID_PATTERN, ChatRequest, ChatResponse, SessionHistory, UserOut
from app.auth.rbac import allowed_access_levels
from app.auth.users import User
from app.core.exceptions import AppError, ChatTimeoutError, NotFoundError, error_details
from app.core.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

SessionIdPath = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]


def agent_context(user: User, session_id: str | None) -> AgentContext:
    return AgentContext(user_id=user.user_id, role=user.role, session_id=session_id or uuid.uuid4().hex)


@router.post("/stream", response_class=EventSourceResponse, summary="Ask a question, stream the answer")
async def chat_stream(
    body: ChatRequest, user: CurrentUser, graph: AgentGraph, settings: SettingsDep
) -> AsyncIterable[ServerSentEvent]:
    context = agent_context(user, body.session_id)
    log.info("chat_started", session_id=context.session_id, streaming=True)
    try:
        async with asyncio.timeout(settings.chat_timeout_seconds):
            async for event in run_chat_turn(graph, body.message, context, tags=["api"]):
                yield ServerSentEvent(event=event.event, data=event.data)
    except AppError as exc:
        log.warning("chat_failed", error_code=exc.error_code, **exc.details)
        yield ServerSentEvent(event="error", data=error_details(exc.error_code, exc.message))
    except TimeoutError:
        log.warning("chat_timeout", seconds=settings.chat_timeout_seconds)
        yield ServerSentEvent(event="error", data=error_details(ChatTimeoutError.error_code, ChatTimeoutError.default_message))
    except Exception:  # a bug: log it fully, tell the user only that something went wrong
        log.exception("chat_crashed")
        yield ServerSentEvent(event="error", data=error_details(AppError.error_code, AppError.default_message))
    yield ServerSentEvent(event="done", data={})
    log.info("chat_finished", session_id=context.session_id)


@router.post("", response_model=ChatResponse, summary="Ask a question, get the whole answer")
async def chat(body: ChatRequest, user: CurrentUser, graph: AgentGraph, settings: SettingsDep) -> ChatResponse:
    context = agent_context(user, body.session_id)
    final: dict | None = None
    try:
        async with asyncio.timeout(settings.chat_timeout_seconds):
            async for event in run_chat_turn(graph, body.message, context, tags=["api"]):
                if event.event == "final":
                    final = event.data
    except TimeoutError as exc:
        raise ChatTimeoutError() from exc
    if final is None:  # cannot happen unless the graph stopped early
        raise AppError()
    return ChatResponse(**final)


@router.get("/sessions/{session_id}", response_model=SessionHistory, summary="Get a conversation")
async def get_session(session_id: SessionIdPath, user: CurrentUser, graph: AgentGraph) -> SessionHistory:
    messages = await load_history(graph, agent_context(user, session_id))
    if not messages:
        # Same answer for "does not exist" and "belongs to someone else": no information leak.
        raise NotFoundError("Conversation not found.")
    return SessionHistory(session_id=session_id, messages=messages)


@router.get("/me", response_model=UserOut, summary="Who am I")
async def me(user: CurrentUser) -> UserOut:
    return UserOut(
        user_id=user.user_id,
        display_name=user.display_name,
        role=user.role.value,
        department=user.department,
        access_levels=[level.value for level in allowed_access_levels(user.role)],
    )
