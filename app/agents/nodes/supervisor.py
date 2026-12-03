"""Supervisor agent: understands the question, breaks it into searches, and decides the route.

1. Intent understanding: knowledge_question, conversational or out_of_scope.
2. Task decomposition:  the question is rewritten to stand alone (resolving "it" from earlier
   turns) and split into 1-3 search queries, with filters only when clearly implied.
3. Routing:             done in code from the intent (graph.py), not by the LLM naming a node.
                        So a manipulated LLM output cannot jump to an arbitrary node.
4. Memory:              loads what is known about the user (long-term memory) and notes new
                        facts or preferences they state, for the memory agent to check and save.

Document and incident IDs ("INC-2026-014") are found with a regular expression, not by the
LLM, so they cannot be invented.

If the LLM fails or returns an invalid plan, a simple fallback plan is used (search with the
question as typed), so the user still gets an answer: graceful degradation.

Prompt injection guardrail: before anything else, the question is checked against known
attack patterns (app/security/prompt_injection.py). A clear attack is never sent to an LLM:
the plan is decided by the guardrail, the response agent gives a fixed refusal, and the
attempt is logged for the security team (pattern names only, not the text).
"""

import re
from collections.abc import Sequence

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.runtime import Runtime
from pydantic import ValidationError

from app.agents.prompts import SUPERVISOR_PROMPT, today, user_context
from app.agents.state import AgentContext, AgentState, QueryPlan
from app.core.config import Settings
from app.core.exceptions import LLMServiceError
from app.core.logging import get_logger
from app.llm.client import ainvoke_llm
from app.memory.long_term import load_memories, rejection_reason
from app.observability.events import emit_event
from app.security.prompt_injection import detect_injection

log = get_logger(__name__)

NODE = "supervisor"
_REFERENCE_ID = re.compile(r"\b(?:INC|ARCH|POL|RB|PS|MN)-[A-Z0-9]+(?:-[A-Z0-9]+)*\b", re.IGNORECASE)


def extract_reference_ids(text: str) -> list[str]:
    """IDs written in the text, upper-cased, without duplicates, in order of appearance."""
    return list(dict.fromkeys(match.upper() for match in _REFERENCE_ID.findall(text)))


def format_history(messages: Sequence[AnyMessage], limit: int) -> str:
    """Recent conversation as plain text, so follow-up questions can be understood."""
    lines = []
    for message in list(messages)[-limit:] if limit else []:
        speaker = "User" if message.type == "human" else "Assistant"
        lines.append(f"{speaker}: {str(message.content)[:500]}")
    return "\n".join(lines)


def fallback_plan(question: str) -> QueryPlan:
    return QueryPlan(
        intent="knowledge_question",
        reasoning="Supervisor unavailable, so searching with the question as typed.",
        standalone_question=question,
        search_queries=[question],
        planned_by="fallback",
    )


def finalize_plan(plan: QueryPlan, question: str, max_queries: int) -> QueryPlan:
    """Rules applied in code to whatever the LLM returned."""
    queries = list(dict.fromkeys(q.strip() for q in plan.search_queries if q and q.strip()))[:max_queries]
    if plan.intent == "knowledge_question" and not queries:
        queries = [plan.standalone_question or question]
    reference_ids = extract_reference_ids(f"{question} {plan.standalone_question}")
    return plan.model_copy(update={"search_queries": queries, "reference_ids": reference_ids})


async def recall(runtime: Runtime[AgentContext]) -> list[str]:
    """The user's long-term memories. Memory problems never stop the answer."""
    if runtime.store is None:
        return []
    try:
        return [memory.text for memory in await load_memories(runtime.store, runtime.context.user_id)]
    except Exception as exc:  # a storage failure: answer without memory
        log.warning("memory_unavailable", error_type=type(exc).__name__)
        emit_event("degraded", NODE, reason="Long-term memory could not be read; answering without it")
        return []


def blocked_plan(question: str) -> QueryPlan:
    return QueryPlan(
        intent="out_of_scope",
        reasoning="The message tries to change the assistant's instructions or access, so it was refused.",
        standalone_question=question,
        planned_by="guardrail",
        guardrail="prompt_injection",
    )


def make_supervisor_node(llm: Runnable, settings: Settings):
    async def supervisor(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
        emit_event("node_started", NODE, description="Understanding the question and planning searches")
        question = state["question"]

        check = detect_injection(question)
        if check.matches:
            emit_event("injection_check", NODE, verdict=check.verdict, patterns=list(check.matches), score=check.score)
        if check.blocked:
            log.warning("prompt_injection_blocked", user_id=runtime.context.user_id, role=runtime.context.role.value,
                        patterns=list(check.matches))
            plan = blocked_plan(question)
            emit_event("plan_ready", NODE, intent=plan.intent, reasoning=plan.reasoning,
                       standalone_question=question, search_queries=[], filters=None, reference_ids=[],
                       planned_by=plan.planned_by)
            return {"plan": plan, "memories": [], "memory_candidates": []}
        memories = await recall(runtime)
        if memories:
            emit_event("memory_recalled", NODE, memories=memories)
        history = format_history(state.get("messages", [])[:-1], settings.agent_history_messages)
        messages = [
            SystemMessage(SUPERVISOR_PROMPT.format(today=today())),
            HumanMessage(
                f"{user_context(memories, state.get('summary', ''))}\n\n"
                f"Recent conversation:\n{history or '(none)'}\n\nLatest user message:\n{question}"
            ),
        ]

        try:
            decision = await ainvoke_llm(llm, messages)
            plan = QueryPlan(**decision.model_dump(), planned_by="llm")
        except (LLMServiceError, OutputParserException, ValidationError) as exc:
            log.warning("supervisor_fallback", error_type=type(exc).__name__)
            emit_event("degraded", NODE, reason="Supervisor LLM failed; using a simple search plan instead")
            plan = fallback_plan(question)

        plan = finalize_plan(plan, question, settings.agent_max_search_queries)
        filters = plan.search_filters()
        emit_event(
            "plan_ready",
            NODE,
            intent=plan.intent,
            reasoning=plan.reasoning,
            standalone_question=plan.standalone_question,
            search_queries=plan.search_queries,
            filters=filters.model_dump(exclude_none=True, mode="json") if filters else None,
            reference_ids=plan.reference_ids,
            planned_by=plan.planned_by,
        )
        log.info("plan_ready", intent=plan.intent, queries=len(plan.search_queries), planned_by=plan.planned_by)
        # New memories are only proposed here; the memory agent checks and saves them at the
        # end of the turn. Acceptable ones are added to this turn's memories so the answer can
        # use them at once.
        candidates = [text.strip() for text in plan.remember if text.strip()]
        usable_now = [text for text in candidates if rejection_reason(text) is None]
        return {"plan": plan, "memories": memories + usable_now, "memory_candidates": candidates}

    return supervisor
