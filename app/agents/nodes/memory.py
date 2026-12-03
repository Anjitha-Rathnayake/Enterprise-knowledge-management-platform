"""Memory agent: runs after the answer, keeps what should be remembered.

1. Long-term memory: checks the facts and preferences the supervisor noted against the
   memory rules (long_term.py) and saves the acceptable ones for this user.
2. Conversation list: records the turn, so the conversation appears in the user's history.
3. Running summary: when enough older messages have built up outside the recent window,
   folds them into the conversation summary with the smaller model (summarizer.py).

It runs after the answer has been written, so it never slows down the answer itself.
Memory is helpful, not essential: any failure here is logged and shown in the activity
panel, and the turn still succeeds.
"""

from langchain_core.runnables import Runnable
from langgraph.runtime import Runtime

from app.agents.state import AgentContext, AgentState
from app.core.config import Settings
from app.core.logging import get_logger
from app.llm.client import ainvoke_llm
from app.memory.long_term import save_memories
from app.memory.short_term import record_turn
from app.memory.summarizer import messages_to_summarize, summary_request
from app.observability.events import emit_event

log = get_logger(__name__)

NODE = "memory_agent"


def make_memory_node(summary_llm: Runnable, settings: Settings):
    async def memory_agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
        emit_event("node_started", NODE, description="Updating memory")
        context, store = runtime.context, runtime.store
        details: dict = {"saved": [], "rejected": [], "summary_updated": False}
        update: dict = {}

        if store is not None:
            try:
                saved, rejected = await save_memories(
                    store, context.user_id, state.get("memory_candidates", []), context.session_id,
                    settings.long_term_memory_max_items,
                )
                details["saved"] = saved
                # Only the reason: a rejected text may be a secret, so it is never echoed or logged.
                details["rejected"] = [reason for _, reason in rejected]
                await record_turn(store, context.user_id, context.session_id, state.get("question", ""))
            except Exception as exc:  # storage failure: the answer is already done, keep it
                log.warning("memory_save_failed", error_type=type(exc).__name__)
                emit_event("degraded", NODE, reason="Memory could not be saved for this turn")

        messages = state.get("messages", [])
        summarized = state.get("summarized_count", 0)
        pending = messages_to_summarize(
            messages, summarized, settings.agent_history_messages, settings.memory_summarize_after_messages
        )
        if pending:
            try:
                reply = await ainvoke_llm(summary_llm, summary_request(state.get("summary", ""), pending))
                update = {"summary": str(reply.content).strip(), "summarized_count": summarized + len(pending)}
                details["summary_updated"] = True
            except Exception as exc:  # keep the old summary; the next turn tries again
                log.warning("summary_failed", error_type=type(exc).__name__)
                emit_event("degraded", NODE, reason="Could not update the conversation summary; kept the previous one")

        emit_event(
            "memory_done",
            NODE,
            **details,
            messages_in_conversation=len(messages),
            summarized_messages=update.get("summarized_count", summarized),
        )
        if details["saved"] or details["rejected"]:
            log.info("memory_updated", saved=len(details["saved"]), rejected=len(details["rejected"]))
        return update

    return memory_agent
