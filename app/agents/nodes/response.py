"""Response agent: writes the final answer.

How the answer is produced depends on the situation:

| Situation                         | Answer                                     | LLM called? |
|-----------------------------------|--------------------------------------------|-------------|
| prompt injection (guardrail)      | fixed refusal                              | no          |
| out_of_scope question             | fixed, brand-safe message                  | no          |
| conversational (hi, thanks, help) | short reply from the conversational prompt | yes         |
| search unavailable                | fixed "temporarily unavailable" message    | no          |
| no relevant sources found         | fixed "couldn't find this" message         | no          |
| relevant sources found            | answer from the sources, with citations    | yes         |
| research: notes from many docs    | answer from the notes, with coverage line  | yes         |
| research: nothing could be read   | fixed "temporarily unavailable" message    | no          |
| tools: all refused / all failed    | fixed "no access" / "unavailable" message  | no          |
| LLM fails                         | fixed "temporarily unavailable" message    | (failed)    |

Fixed messages are used whenever there is no evidence to answer from: if the LLM is never
asked, it cannot make something up. Citations in the answer are extracted and checked
against the retrieved sources, and sensitive data (card numbers, secrets) is masked before
the answer is stored. The validator agent then checks the answer (validator.py).
"""

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.runtime import Runtime

from app.agents.citations import extract_citations, normalize_citations
from app.agents.prompts import (
    CONVERSATIONAL_PROMPT,
    LLM_UNAVAILABLE_MESSAGE,
    NOT_FOUND_MESSAGE,
    OUT_OF_SCOPE_MESSAGE,
    PROMPT_INJECTION_MESSAGE,
    RESEARCH_RESPONSE_PROMPT,
    RESPONSE_PROMPT,
    SEARCH_UNAVAILABLE_MESSAGE,
    TOOLS_DENIED_MESSAGE,
    TOOLS_UNAVAILABLE_MESSAGE,
    format_sources,
    research_coverage,
    today,
    user_context,
)
from app.agents.state import AgentContext, AgentState
from app.core.config import Settings
from app.core.exceptions import LLMServiceError
from app.core.logging import get_logger
from app.llm.client import ainvoke_llm, model_used
from app.observability.events import emit_event
from app.security.sensitive_data import mask_sensitive

log = get_logger(__name__)

NODE = "response_agent"


def _fixed_answer(text: str, reason: str) -> dict:
    emit_event("response_done", NODE, mode="fixed_message", reason=reason, citations=[])
    return {"answer": text, "citations": [], "messages": [AIMessage(text)], "answered_by": "fixed"}


def make_response_node(llm: Runnable, settings: Settings):
    async def response_agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
        plan = state.get("plan")
        recent = state.get("messages", [])[-(settings.agent_history_messages + 1) :]  # includes this question
        chunks = state.get("retrieved") or []
        retrieval = state.get("retrieval")
        background = user_context(state.get("memories", []), state.get("summary", ""))

        if plan is not None and plan.guardrail == "prompt_injection":
            return _fixed_answer(PROMPT_INJECTION_MESSAGE, "prompt_injection")
        if plan is None or plan.intent == "out_of_scope":
            return _fixed_answer(OUT_OF_SCOPE_MESSAGE, "out_of_scope")
        research = state.get("research")
        if plan.intent == "conversational":
            system = CONVERSATIONAL_PROMPT.format(user_context=background)
        elif research is not None:
            if research.selected and not research.read:  # every reading call failed
                return _fixed_answer(LLM_UNAVAILABLE_MESSAGE, "llm_unavailable")
            if not research.notes:  # nothing chosen, or nothing relevant in what was read
                return _fixed_answer(NOT_FOUND_MESSAGE, "no_relevant_sources")
            system = RESEARCH_RESPONSE_PROMPT.format(
                today=today(), user_context=background, coverage=research_coverage(research, chunks), notes=research.notes
            )
        elif plan.intent == "tool_question" and not chunks:
            runs = state.get("tool_runs", [])
            if retrieval is not None and retrieval.error:  # could not even choose tools
                return _fixed_answer(LLM_UNAVAILABLE_MESSAGE, "llm_unavailable")
            if runs and all(run["status"] == "denied" for run in runs):
                return _fixed_answer(TOOLS_DENIED_MESSAGE, "tools_denied")
            if any(run["status"] == "failed" for run in runs):
                return _fixed_answer(TOOLS_UNAVAILABLE_MESSAGE, "tools_unavailable")
            return _fixed_answer(NOT_FOUND_MESSAGE, "no_relevant_sources")
        elif retrieval is not None and retrieval.error:
            return _fixed_answer(SEARCH_UNAVAILABLE_MESSAGE, "search_unavailable")
        elif not chunks:
            return _fixed_answer(NOT_FOUND_MESSAGE, "no_relevant_sources")
        else:
            system = RESPONSE_PROMPT.format(today=today(), sources=format_sources(chunks), user_context=background)

        emit_event("node_started", NODE, description="Writing the answer", sources=len(chunks))
        try:
            reply = await ainvoke_llm(llm, [SystemMessage(system), *recent])
        except LLMServiceError:
            return _fixed_answer(LLM_UNAVAILABLE_MESSAGE, "llm_unavailable")

        # Masked before it is stored: an answer quoting a document may contain a card number.
        masked = mask_sensitive(normalize_citations(str(reply.content)).strip())
        answer = masked.text
        citations = extract_citations(answer, chunks)
        emit_event(
            "response_done",
            NODE,
            mode="llm",
            model=model_used(reply),
            citations=[citation.model_dump() for citation in citations],
            unverified_citations=[f"{c.doc_id}: {c.section}" for c in citations if not c.verified],
            masked=masked.kinds,
        )
        # The citations travel with the message, so a reopened conversation can still show
        # them. response_metadata is never sent back to the LLM provider.
        message = AIMessage(answer, response_metadata={"citations": [c.model_dump() for c in citations]})
        return {"answer": answer, "citations": citations, "messages": [message], "answered_by": "llm"}

    return response_agent
