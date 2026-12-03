"""Runs one chat turn through the graph and turns LangGraph's streams into simple events.

LangGraph streams three kinds of output at the same time:
- "custom":   our activity events (plan made, tool called, retrieval done, ...)
- "updates":  a node finished and what it changed  -> shows the active node in LangGraph
- "messages": tokens from LLM calls                 -> the answer appearing word by word

They are translated into ChatEvents, the single format used by the API (sent as Server-Sent
Events) and by the terminal chat. So both show exactly the same thing.

    session         {session_id}
    activity        {type, node, time, ...}     an agent event
    node_completed  {node}                       a graph node finished
    token           {text}                       a piece of the answer
    final           {answer, citations, sources, intent, retrieval, research, validation}
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from app.agents.state import AgentContext, new_turn
from app.core.logging import get_logger
from app.memory.short_term import thread_id as conversation_key
from app.observability.tracing import run_config
from app.security.input_validation import clean_user_message

log = get_logger(__name__)

ANSWER_NODE = "response_agent"  # only this node's LLM tokens are part of the answer


@dataclass(frozen=True)
class ChatEvent:
    event: str
    data: dict[str, Any]


def thread_id(context: AgentContext) -> str:
    """Conversation key. Includes the user ID, so one user can never load another's session."""
    return conversation_key(context.user_id, context.session_id)


def turn_config(context: AgentContext, tags: list[str] | None = None) -> RunnableConfig:
    config = run_config(
        "chat_turn",
        user_id=context.user_id,
        role=context.role.value,
        session_id=context.session_id,
        tags=tags or [],
    )
    config["configurable"] = {"thread_id": thread_id(context)}
    return config


async def run_chat_turn(
    graph: CompiledStateGraph, question: str, context: AgentContext, tags: list[str] | None = None
) -> AsyncIterator[ChatEvent]:
    config = turn_config(context, tags)
    yield ChatEvent("session", {"session_id": context.session_id})

    # Input guardrail, BEFORE the graph: the graph's first checkpoint stores the message, and
    # the LLM provider and traces see it. So invisible characters are removed and secrets and
    # personal identifiers masked here. Only the kinds masked are reported, never the values.
    cleaned = clean_user_message(question)
    yield ChatEvent("activity", {"type": "input_checked", "node": "guardrails", "time": _now(),
                                 "masked": cleaned.kinds, "normalized": cleaned.text != question and not cleaned.kinds})
    if cleaned.changed:
        log.info("input_masked", kinds=cleaned.kinds)

    async for mode, chunk in graph.astream(
        new_turn(cleaned.text), config=config, context=context, stream_mode=["custom", "updates", "messages"]
    ):
        if mode == "custom":
            yield ChatEvent("activity", chunk)
        elif mode == "updates":
            for node in chunk:
                yield ChatEvent("node_completed", {"node": node})
        elif mode == "messages":
            message, metadata = chunk
            if metadata.get("langgraph_node") == ANSWER_NODE and isinstance(message, AIMessageChunk) and message.content:
                yield ChatEvent("token", {"text": str(message.content)})

    state = (await graph.aget_state(config)).values
    yield ChatEvent("final", final_payload(state, context.session_id))


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def final_payload(state: dict[str, Any], session_id: str) -> dict[str, Any]:
    """The finished turn: the answer plus everything needed to explain it."""
    plan = state.get("plan")
    retrieval = state.get("retrieval")
    return {
        "session_id": session_id,
        "answer": state.get("answer", ""),
        "intent": plan.intent if plan else None,
        "citations": [citation.model_dump() for citation in state.get("citations", [])],
        "sources": [
            {
                "citation": chunk.citation,
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "section": chunk.section,
                "document_type": chunk.document_type,
                "access_level": chunk.access_level,
                "created_date": chunk.created_date,
                "score": round(chunk.score, 4),
                "dense_score": round(chunk.dense_score, 4) if chunk.dense_score is not None else None,
                "keyword_score": round(chunk.sparse_score, 4) if chunk.sparse_score is not None else None,
                "text": chunk.text,
            }
            for chunk in state.get("retrieved", [])
        ],
        "retrieval": retrieval.model_dump() if retrieval else None,
        # For research questions: what was planned, read and failed (the notes stay server-side).
        "research": research.model_dump(exclude={"notes"}) if (research := state.get("research")) else None,
        "validation": validation.model_dump() if (validation := state.get("validation")) else None,
    }


async def load_history(graph: CompiledStateGraph, context: AgentContext) -> list[dict[str, Any]]:
    """Messages of a conversation, oldest first, with each answer's citations. Empty if the
    session does not exist."""
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id(context)}})
    messages = (snapshot.values or {}).get("messages", [])
    return [
        {
            "role": "user" if m.type == "human" else "assistant",
            "content": str(m.content),
            "citations": (m.response_metadata or {}).get("citations", []) if m.type == "ai" else [],
        }
        for m in messages
    ]
