"""Short-term memory: each conversation's messages, and the list of a user's conversations.

Two LangGraph storage pieces, both SQLite files in MEMORY_DIR so they survive restarts:

- Checkpointer (checkpoints.sqlite): LangGraph saves the graph state after every step, per
  conversation (thread_id = "<user_id>:<session_id>"). This is what lets a follow-up
  question see the earlier turns, and lets a conversation continue after a restart.

- Store (store.sqlite): a key-value store with namespaces, shared by all conversations.
  Used here for the list of each user's conversations (title, dates, number of turns), and
  by long_term.py for the facts and preferences remembered about each user.

Privacy: everything is keyed by user ID, and the API only ever passes the signed-in user's
ID, so one user can never list, read or delete another user's conversations.
"""

import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.store.sqlite.aio import AsyncSqliteStore

from app.core.config import Settings
from app.core.logging import get_logger

log = get_logger(__name__)

CONVERSATIONS = "conversations"
TITLE_MAX_CHARS = 60


@dataclass
class MemoryBackends:
    checkpointer: BaseCheckpointSaver
    store: BaseStore
    persistent: bool  # False: lost when the process stops


def thread_id(user_id: str, session_id: str) -> str:
    """Conversation key. Includes the user ID, so one user can never load another's session."""
    return f"{user_id}:{session_id}"


def user_key(user_id: str) -> str:
    """The user's part of a store namespace.

    Store namespaces may not contain dots ("viewer.demo" does), so a hash of the user ID is
    used. It is fixed per user, and the memory database holds no readable user IDs.
    """
    return "u" + hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:32]


@asynccontextmanager
async def open_memory_backends(settings: Settings, serde: SerializerProtocol) -> AsyncIterator[MemoryBackends]:
    """Open the checkpointer and store, and close the database files afterwards.

    If the SQLite files cannot be opened (e.g. the folder is read-only), memory falls back to
    the process's RAM with a warning: the assistant keeps working, only without persistence.
    """
    if settings.memory_backend == "memory":
        yield MemoryBackends(InMemorySaver(serde=serde), InMemoryStore(), persistent=False)
        return

    folder = Path(settings.memory_dir)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint_conn = await aiosqlite.connect(folder / "checkpoints.sqlite")
        # isolation_level=None: the store starts its own transactions (as in LangGraph's own
        # AsyncSqliteStore.from_conn_string); Python's automatic ones would clash with them.
        store_conn = await aiosqlite.connect(folder / "store.sqlite", isolation_level=None)
    except (OSError, aiosqlite.Error) as exc:
        log.warning("memory_not_persistent", reason=str(exc), folder=str(folder))
        yield MemoryBackends(InMemorySaver(serde=serde), InMemoryStore(), persistent=False)
        return

    try:
        checkpointer = AsyncSqliteSaver(checkpoint_conn, serde=serde)
        store = AsyncSqliteStore(store_conn)
        await checkpointer.setup()  # creates the tables on first use
        await store.setup()
        log.info("memory_ready", backend="sqlite", folder=str(folder))
        yield MemoryBackends(checkpointer, store, persistent=True)
    finally:
        await checkpoint_conn.close()
        await store_conn.close()


# --- The list of a user's conversations --------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def conversation_title(first_question: str) -> str:
    text = " ".join(first_question.split())
    return text if len(text) <= TITLE_MAX_CHARS else text[: TITLE_MAX_CHARS - 1].rstrip() + "…"


async def record_turn(store: BaseStore, user_id: str, session_id: str, question: str) -> None:
    """Add a turn to the conversation list (created on the first turn, titled by its question)."""
    namespace = (CONVERSATIONS, user_key(user_id))
    existing = await store.aget(namespace, session_id)
    now = _now()
    if existing is None:
        value = {"title": conversation_title(question), "created_at": now, "updated_at": now, "turns": 1}
    else:
        value = existing.value | {"updated_at": now, "turns": int(existing.value.get("turns", 0)) + 1}
    await store.aput(namespace, session_id, value)


async def list_conversations(store: BaseStore, user_id: str, limit: int) -> list[dict[str, Any]]:
    """The user's conversations, most recently used first."""
    items = await store.asearch((CONVERSATIONS, user_key(user_id)), limit=1000)
    conversations = [{"session_id": item.key, **item.value} for item in items]
    conversations.sort(key=lambda c: c.get("updated_at", ""), reverse=True)
    return conversations[:limit]


async def delete_conversation(
    store: BaseStore, checkpointer: BaseCheckpointSaver, user_id: str, session_id: str
) -> bool:
    """Delete the conversation's messages and its list entry. False if it did not exist."""
    namespace = (CONVERSATIONS, user_key(user_id))
    if await store.aget(namespace, session_id) is None:
        return False
    await checkpointer.adelete_thread(thread_id(user_id, session_id))
    await store.adelete(namespace, session_id)
    return True
