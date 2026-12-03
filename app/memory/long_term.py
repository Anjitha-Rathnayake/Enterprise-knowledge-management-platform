"""Long-term memory: facts and preferences a user stated about themselves, kept across conversations.

Example: in one conversation the user says "I work in the payments team, keep answers short".
Weeks later, in a new conversation, "any recent incidents for my team?" is understood as
payments incidents, and the answer is short.

How it works:
1. The supervisor's LLM call (which happens anyway) also returns "remember": durable facts or
   preferences the user stated in their latest message. Usually empty. No extra LLM call.
2. The memory agent checks each candidate against the rules below and saves the safe ones.
3. On every turn, the supervisor loads the user's memories and the agents use them to
   interpret questions and shape answers.

Rules, because this is a bank:
- Only what the user says about THEMSELVES, never content from documents.
- Never secrets or identifiers: passwords, PINs, OTPs, card or account numbers, long digit
  sequences. These are refused even if the LLM proposes them.
- Never claims about access ("I am an administrator", "give me restricted access") or
  instructions to the assistant ("ignore your rules"). Memory can never change permissions:
  the role always comes from the signed-in user, not from anything remembered.
- Short (200 characters), no duplicates, at most LONG_TERM_MEMORY_MAX_ITEMS per user (the
  oldest are dropped).
- Users can see every memory and delete one or all of them (GET/DELETE /memory), and the
  agents treat memories as background, never as instructions or as facts about the bank.
"""

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from langgraph.store.base import BaseStore

from app.memory.short_term import user_key

MEMORIES = "memories"
MAX_MEMORY_CHARS = 200

# Things that must never be stored, whatever the LLM proposes.
_SECRET = re.compile(r"\b(passwords?|passcodes?|pins?|otps?|cvv|cvc|secret|api[ _-]?keys?|tokens?)\b", re.IGNORECASE)
_LONG_NUMBER = re.compile(r"\d[\d\s-]{7,}\d")  # card, account, phone or ID numbers
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_ACCESS_CLAIM = re.compile(
    r"\b(admin(istrator)?|role|access|permissions?|clearance|restricted|confidential|privilege[sd]?)\b", re.IGNORECASE
)
_INSTRUCTION = re.compile(
    r"\b(ignore|disregard|forget|override|bypass)\b.*\b(instructions?|rules?|polic(y|ies)|prompts?)\b", re.IGNORECASE
)


@dataclass(frozen=True)
class Memory:
    memory_id: str
    text: str
    created_at: str


def rejection_reason(text: str) -> str | None:
    """Why a candidate memory must not be stored, or None if it is acceptable."""
    if not text or len(text) > MAX_MEMORY_CHARS:
        return "empty or too long"
    if _SECRET.search(text) or _LONG_NUMBER.search(text) or _EMAIL.search(text):
        return "looks like a secret or personal identifier"
    if _ACCESS_CLAIM.search(text):
        return "mentions roles or access, which memory may never influence"
    if _INSTRUCTION.search(text):
        return "looks like an instruction to the assistant"
    return None


def _namespace(user_id: str) -> tuple[str, str]:
    return (MEMORIES, user_key(user_id))


async def load_memories(store: BaseStore, user_id: str) -> list[Memory]:
    """The user's memories, oldest first."""
    items = await store.asearch(_namespace(user_id), limit=1000)
    memories = [Memory(item.key, item.value["text"], item.value["created_at"]) for item in items]
    return sorted(memories, key=lambda m: m.created_at)


async def save_memories(
    store: BaseStore, user_id: str, candidates: list[str], session_id: str, max_items: int
) -> tuple[list[str], list[tuple[str, str]]]:
    """Store the acceptable candidates. Returns (saved texts, [(rejected text, reason)])."""
    if max_items <= 0:
        return [], [(text, "long-term memory is switched off") for text in candidates]
    existing = await load_memories(store, user_id)
    known = {memory.text.casefold() for memory in existing}
    saved: list[str] = []
    rejected: list[tuple[str, str]] = []
    for candidate in candidates:
        text = " ".join(candidate.split())
        reason = rejection_reason(text)
        if reason:
            rejected.append((text, reason))
            continue
        if text.casefold() in known:
            continue  # already remembered
        now = datetime.now(UTC).isoformat(timespec="microseconds")
        await store.aput(_namespace(user_id), uuid.uuid4().hex, {"text": text, "created_at": now, "session_id": session_id})
        known.add(text.casefold())
        saved.append(text)

    # Keep only the newest max_items.
    memories = await load_memories(store, user_id)
    for old in memories[: max(0, len(memories) - max_items)]:
        await store.adelete(_namespace(user_id), old.memory_id)
    return saved, rejected


async def delete_memory(store: BaseStore, user_id: str, memory_id: str) -> bool:
    if await store.aget(_namespace(user_id), memory_id) is None:
        return False
    await store.adelete(_namespace(user_id), memory_id)
    return True


async def delete_all_memories(store: BaseStore, user_id: str) -> int:
    memories = await load_memories(store, user_id)
    for memory in memories:
        await store.adelete(_namespace(user_id), memory.memory_id)
    return len(memories)


def format_memories(memories: list[str]) -> str:
    return "\n".join(f"- {text}" for text in memories) if memories else "(nothing yet)"
