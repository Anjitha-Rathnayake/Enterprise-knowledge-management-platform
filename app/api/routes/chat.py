"""Chat endpoints.

POST   /chat/stream          Server-Sent Events: the answer and the agents' activity, live.
POST   /chat                 The same turn as one JSON response (for simple clients and tests).
GET    /chat/sessions        The caller's conversations, most recent first.
GET    /chat/sessions/{id}   The messages of one of the caller's conversations.
DELETE /chat/sessions/{id}   Delete one of the caller's conversations.

All need a login token (see auth.py). Sending a message costs one token from the user's
rate-limit bucket (429 when empty); reading history does not.

Streamed event types, in order:
    session          {session_id}                    always first
    activity         {type, node, time, ...}         agent events (plan, tool calls, retrieval...)
    node_completed   {node}                          a LangGraph node finished
    token            {text}                          a piece of the answer
    final            {answer, citations, sources, intent, retrieval, research}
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

from fastapi import APIRouter, Path, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.agents.runner import load_history, run_chat_turn
from app.agents.state import AgentContext
from app.api.dependencies import AgentGraph, CurrentUser, RateLimitedUser, SettingsDep
from app.api.schemas import SESSION_ID_PATTERN, ChatRequest, ChatResponse, ConversationSummary, SessionHistory
from app.auth.users import User
from app.core.exceptions import AppError, ChatTimeoutError, NotFoundError, error_details
from app.core.logging import get_logger
from app.memory.short_term import delete_conversation, list_conversations

log = get_logger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

SessionIdPath = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]


def agent_context(user: User, session_id: str | None) -> AgentContext:
    return AgentContext(user_id=user.user_id, role=user.role, session_id=session_id or uuid.uuid4().hex)


@router.post("/stream", response_class=EventSourceResponse, summary="Ask a question, stream the answer")
async def chat_stream(
    body: ChatRequest, user: RateLimitedUser, graph: AgentGraph, settings: SettingsDep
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
async def chat(body: ChatRequest, user: RateLimitedUser, graph: AgentGraph, settings: SettingsDep) -> ChatResponse:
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


@router.get("/sessions", response_model=list[ConversationSummary], summary="List my conversations")
async def list_sessions(user: CurrentUser, graph: AgentGraph, settings: SettingsDep) -> list[ConversationSummary]:
    if graph.store is None:
        return []
    conversations = await list_conversations(graph.store, user.user_id, settings.conversation_list_limit)
    return [ConversationSummary(**conversation) for conversation in conversations]


@router.delete("/sessions/{session_id}", status_code=204, summary="Delete a conversation")
async def delete_session(session_id: SessionIdPath, user: CurrentUser, graph: AgentGraph) -> Response:
    deleted = graph.store is not None and await delete_conversation(
        graph.store, graph.checkpointer, user.user_id, session_id
    )
    if not deleted:
        raise NotFoundError("Conversation not found.")
    log.info("conversation_deleted", session_id=session_id)
    return Response(status_code=204)


@router.get("/sessions/{session_id}", response_model=SessionHistory, summary="Get a conversation")
async def get_session(session_id: SessionIdPath, user: CurrentUser, graph: AgentGraph) -> SessionHistory:
    messages = await load_history(graph, agent_context(user, session_id))
    if not messages:
        # Same answer for "does not exist" and "belongs to someone else": no information leak.
        raise NotFoundError("Conversation not found.")
    return SessionHistory(session_id=session_id, messages=messages)
