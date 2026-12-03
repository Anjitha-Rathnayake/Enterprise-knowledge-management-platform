"""Tool agent: answers "tool_question"s with live data (MCP server) and exact counts (analysis).

1. An LLM call (tool calling) chooses which tools to call, with which arguments. The prompt
   lists only the tools the user's role may use. It then sees the results and may call more
   tools for a part still missing (ReAct loop: at most TOOL_MAX_ROUNDS rounds and
   TOOL_MAX_CALLS calls; the same call never runs twice).
2. Calls chosen together run at the same time. Each tool checks the role itself (registry.py), so a call
   the LLM should not have made is refused ("denied"), whatever the prompt said.
3. Results become sources ([MCP-SERVICE-STATUS: Result]), screened for injected instructions
   like any document, and the response agent answers from them with citations.

Failures are contained: a tool that fails is "failed" and the others are used; if every call
was refused or failed, the response agent gives a fixed message instead of guessing.
"""

import asyncio
import uuid
from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.runtime import Runtime

from app.agents.prompts import TOOL_PROMPT
from app.agents.state import AgentContext, AgentState, RetrievalReport
from app.core.config import Settings
from app.core.exceptions import AppError, AuthorizationError, LLMServiceError
from app.core.logging import get_logger
from app.llm.client import ainvoke_llm
from app.observability.events import emit_event
from app.retrieval.models import RetrievedChunk
from app.security.input_validation import contains_injection
from app.tools.registry import allowed_tools

log = get_logger(__name__)

NODE = "tool_executor"
# How each tool's results are cited, e.g. [MCP-INCIDENT-RECORD: Result].
SOURCE_IDS = {
    "service_status": ("MCP-SERVICE-STATUS", "Service status (live)"),
    "employee_directory": ("MCP-EMPLOYEE-DIRECTORY", "Employee directory (live)"),
    "incident_record": ("MCP-INCIDENT-RECORD", "Incident ticket (live)"),
    "python_analysis": ("PYTHON-ANALYSIS", "Document analysis (computed)"),
}
PLANNER_FAILED = "tool_planner_unavailable"
# What the LLM is told about a call that gave no data (it never sees why in more detail).
TOOL_FEEDBACK = {"denied": "Refused: this user's role may not use this tool.", "failed": "The tool is unavailable."}


def _key(call: dict) -> str:
    """Identical calls (same tool, same arguments) run only once per question."""
    return f"{call['name']}:{sorted(call['args'].items())}"


def as_source(tool: str, text: str, number: int) -> RetrievedChunk:
    doc_id, title = SOURCE_IDS.get(tool, (tool.upper().replace("_", "-"), tool))
    section = "Result" if number == 1 else f"Result {number}"
    return RetrievedChunk(
        chunk_id=f"{doc_id}#{number:02d}", doc_id=doc_id, title=title, section=section, text=text,
        document_type="tool_result", department="-", access_level="internal",
        created_date=date.today().isoformat(), source_path=f"tool://{tool}", score=1.0,
    )


async def run_tool(tool: BaseTool, args: dict) -> tuple[str, str]:
    """(status, text). Refusals and service failures are results, not crashes."""
    try:
        message = await tool.ainvoke({"type": "tool_call", "id": f"call_{uuid.uuid4().hex[:12]}",
                                      "name": tool.name, "args": args})
        return "ok", str(message.content)
    except AuthorizationError:
        return "denied", ""
    except (AppError, ValueError) as exc:  # service down, timeout, invalid arguments
        log.warning("tool_failed", tool=tool.name, error_type=type(exc).__name__)
        return "failed", ""


def make_tool_executor_node(llm: Runnable, tools: list[BaseTool], settings: Settings):
    by_name = {tool.name: tool for tool in tools}

    async def tool_executor(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
        role = runtime.context.role
        question = state["plan"].standalone_question or state["question"]
        usable = [name for name in allowed_tools(role) if name in by_name]
        emit_event("node_started", NODE, description=f"Choosing tools ({', '.join(usable)})")

        today = date.today()
        system = TOOL_PROMPT.format(max_calls=settings.tool_max_calls, allowed_tools=", ".join(usable) or "none",
                                    today=today.isoformat(), year=today.year)
        messages = [SystemMessage(system), HumanMessage(question)]
        runs, sources, counts, done = [], [], {}, set()
        # ReAct loop: choose tools, see the results, choose more for any part still missing.
        # The models used make one call per reply, so a two-part question needs two rounds.
        for round_number in range(settings.tool_max_rounds):
            try:
                reply = await ainvoke_llm(llm, messages)
            except LLMServiceError:
                if round_number == 0:
                    emit_event("degraded", NODE, reason="Could not choose tools: the language model is unavailable")
                    return {"tool_runs": [], "retrieved": [], "retrieval": RetrievalReport(error=PLANNER_FAILED)}
                break  # answer from what the first round found
            budget = settings.tool_max_calls - len(runs)
            calls = [c for c in (reply.tool_calls or [])
                     if c["name"] in by_name and _key(c) not in done][:budget]
            if not calls:
                break
            for call in calls:
                done.add(_key(call))
                emit_event("tool_call", NODE, tool=call["name"], args=call["args"], round=round_number + 1)
            outcomes = await asyncio.gather(*(run_tool(by_name[call["name"]], call["args"]) for call in calls))

            messages.append(reply.model_copy(update={"tool_calls": calls}))
            for call, (status, text) in zip(calls, outcomes, strict=True):
                if status == "ok" and contains_injection(text):
                    status, text = "failed", ""  # tool output is data; instructions in it are not used
                    emit_event("passages_dropped", NODE, citations=[call["name"]],
                               reason="The tool result contained instructions for the assistant, so it was not used")
                runs.append({"tool": call["name"], "args": call["args"], "status": status})
                emit_event("tool_result", NODE, tool=call["name"], status=status, chars=len(text))
                if status == "ok":
                    counts[call["name"]] = counts.get(call["name"], 0) + 1
                    sources.append(as_source(call["name"], text, counts[call["name"]]))
                messages.append(ToolMessage(TOOL_FEEDBACK.get(status, text) or text, tool_call_id=call["id"]))
            if len(runs) >= settings.tool_max_calls:
                break
        if any(run["status"] == "denied" for run in runs):
            log.warning("tool_denied_in_plan", role=role.value, tools=[r["tool"] for r in runs if r["status"] == "denied"])

        report = RetrievalReport(queries=[question], candidates=len(sources),
                                 partial=any(run["status"] != "ok" for run in runs))
        return {"tool_runs": runs, "retrieved": sources, "retrieval": report}

    return tool_executor
