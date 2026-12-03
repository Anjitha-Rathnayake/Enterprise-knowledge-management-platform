"""Validator agent: checks the answer before it is saved and shown as final.

Runs after the response agent, on every answer an LLM wrote (checks in
app/security/guardrails.py):

- blocked  the answer repeats the assistant's own instructions: replaced by a fixed message.
- flagged  a citation matches no source, the answer cites nothing, or a figure appears in no
           source: the answer is kept and a note tells the reader what to check. Tone issues
           (mentions of the AI model, speculation) are only reported in the activity panel.
- passed   nothing found.

The answer streams to the user while it is written, so the validator cannot un-show text.
What it changes is the FINAL answer: the one the UI shows once the turn ends, the one saved
in the conversation, and the one the API returns. The stored message is replaced (same
message ID), so a reopened conversation shows the checked version.

Fixed messages need no checking: no LLM wrote them.
"""

from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from app.agents.prompts import ANSWER_WITHHELD_MESSAGE
from app.agents.state import AgentContext, AgentState, ValidationReport
from app.core.logging import get_logger
from app.observability.events import emit_event
from app.security.guardrails import check_answer

log = get_logger(__name__)

NODE = "validator"
GROUNDED_INTENTS = {"knowledge_question", "research_question", "tool_question"}


def make_validator_node():
    async def validator(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
        if state.get("answered_by") != "llm":
            emit_event("validation_done", NODE, status="skipped", issues=[], note_added=False)
            return {"validation": ValidationReport(status="skipped")}

        emit_event("node_started", NODE, description="Checking the answer: grounding, citations, safety, tone")
        plan = state.get("plan")
        answer = state.get("answer", "")
        citations = state.get("citations", [])
        check = check_answer(answer, state.get("retrieved", []), citations,
                             grounded=plan is not None and plan.intent in GROUNDED_INTENTS)
        report = ValidationReport(status=check.status, issues=check.issues, note_added=bool(check.note))
        emit_event("validation_done", NODE, status=report.status, issues=report.issues, note_added=report.note_added)
        if check.issues:
            log.warning("answer_validation", status=report.status, checks=[i["check"] for i in check.issues],
                        user_id=runtime.context.user_id)

        if check.blocked:
            answer, citations = ANSWER_WITHHELD_MESSAGE, []
        elif check.note:
            answer = f"{answer}\n\n{check.note}"
        else:
            return {"validation": report}

        # Replace the stored answer (same ID: add_messages replaces instead of appending).
        last = state["messages"][-1]
        metadata = {**(last.response_metadata or {}), "citations": [c.model_dump() for c in citations]}
        message = AIMessage(answer, id=last.id, response_metadata=metadata)
        return {"answer": answer, "citations": citations, "messages": [message], "validation": report}

    return validator
