"""Chat with the agent graph in the terminal, with a live view of what the agents do.

Run from the project folder:
    python -m scripts.chat                                   # interactive, role analyst
    python -m scripts.chat --role viewer
    python -m scripts.chat "What caused INC-2026-014?"       # one question, then exit

Type "exit" to quit. The conversation is remembered for the session (follow-up questions work).
Each question is one trace in LangSmith, grouped by session.
"""

import argparse
import asyncio
import sys
import uuid

from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.store.memory import InMemoryStore

from app.agents.graph import build_graph, create_memory_checkpointer, open_agent_dependencies
from app.agents.citations import normalize_citations
from app.agents.runner import run_chat_turn
from app.agents.state import AgentContext
from app.auth.rbac import Role
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import setup_logging
from app.observability.tracing import configure_tracing
from scripts import use_utf8_output

GREY, RESET = "\033[90m", "\033[0m"


def describe(event: dict) -> str:
    """One line per agent event, a text preview of the UI's activity panel."""
    kind, node = event["type"], event["node"]
    if kind == "node_started":
        return f"[{node}] {event.get('description', 'started')}"
    if kind == "plan_ready":
        parts = [f"intent={event['intent']}", f"queries={event['search_queries']}"]
        if event.get("filters"):
            parts.append(f"filters={event['filters']}")
        if event.get("reference_ids"):
            parts.append(f"ids={event['reference_ids']}")
        return f"[{node}] plan ({event['planned_by']}): " + ", ".join(parts) + f"\n      why: {event['reasoning']}"
    if kind == "tool_call":
        return f"[{node}] tool {event['tool']}({event['args']})"
    if kind == "retrieval_retry":
        return f"[{node}] retry: {event['reason']}"
    if kind == "retrieval_done":
        sources = ", ".join(s["citation"] for s in event["sources"]) or "none"
        return f"[{node}] retrieval {event['status']}: {len(event['sources'])} sources from {event['candidates']} candidates: {sources}"
    if kind == "response_done":
        extra = f" model={event.get('model')}" if event.get("model") else f" ({event.get('reason')})"
        unverified = event.get("unverified_citations")
        return f"[{node}] answer done{extra}" + (f"  UNVERIFIED citations: {unverified}" if unverified else "")
    if kind == "tool_result":
        return f"[{node}] {event['tool']}: {event['status']}"
    if kind == "input_checked":
        return f"[{node}] input checked, masked: {event['masked'] or 'nothing'}"
    if kind == "injection_check":
        return f"[{node}] injection check: {event['verdict']} {event['patterns']}"
    if kind == "passages_dropped":
        return f"[{node}] dropped (instructions inside): {event['citations']}"
    if kind == "validation_done":
        return f"[{node}] validation {event['status']}: {[i['check'] for i in event['issues']]}"
    if kind == "research_plan":
        docs = ", ".join(d["doc_id"] for d in event["documents"])
        return f"[{node}] research plan ({event['planned_by']}): {docs}\n      extract: {event['aspects']}"
    if kind == "research_split":
        return f"[{node}] split at depth {event['depth']}: {event['halves']}"
    if kind == "research_batch":
        return f"[{node}] {event['status']} at depth {event['depth']}: {event['documents']}"
    if kind == "research_condense":
        return f"[{node}] condensed notes {event['chars_before']} -> {event['chars_after']} chars"
    if kind == "research_done":
        return (f"[{node}] read {len(event['read'])}/{len(event['selected'])} documents, "
                f"{event['llm_calls']} LLM calls, depth {event['max_depth']}, failed {event['failed']}")
    if kind == "memory_recalled":
        return f"[{node}] recalled about you: {event['memories']}"
    if kind == "memory_done":
        parts = [f"remembered {event['saved']}" if event.get("saved") else "",
                 f"refused {len(event['rejected'])} ({', '.join(event['rejected'])})" if event.get("rejected") else "",
                 "summary updated" if event.get("summary_updated") else ""]
        return f"[{node}] memory: " + (", ".join(p for p in parts if p) or "nothing new")
    if kind == "degraded":
        return f"[{node}] DEGRADED: {event['reason']}"
    return f"[{node}] {kind}"


async def ask(graph, question: str, context: AgentContext) -> None:
    """Uses the same event stream as the API (app/agents/runner.py), printed as text."""
    streamed_answer = False
    streamed_text = ""
    final: dict = {}
    async for event in run_chat_turn(graph, question, context, tags=["cli"]):
        if event.event == "activity":
            prefix = "\n" if streamed_answer else ""
            print(f"{prefix}{GREY}  · {describe(event.data)}{RESET}", flush=True)
        elif event.event == "token":
            if not streamed_answer:
                print("\nAssistant: ", end="")
                streamed_answer = True
            print(event.data["text"], end="", flush=True)
            streamed_text += event.data["text"]
        elif event.event == "final":
            final = event.data

    if not streamed_answer:  # fixed messages are not streamed by an LLM
        print(f"\nAssistant: {final.get('answer', '')}")
    elif final.get("answer", "") != normalize_citations(streamed_text).strip():  # the validator changed it
        print(f"\n{GREY}[validator] final answer:{RESET}\n{final.get('answer', '')}")
    print()
    if final.get("citations"):
        print("Sources:")
        for citation in final["citations"]:
            mark = "✓" if citation["verified"] else "✗ not among retrieved sources"
            print(f"  {mark} [{citation['doc_id']}: {citation['section']}] {citation.get('title') or ''}")
    print()


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    context = AgentContext(user_id=args.user, role=Role(args.role), session_id=uuid.uuid4().hex)
    async with open_agent_dependencies(settings) as deps:
        # Memory lasts for this terminal session only; the API keeps it on disk.
        graph = build_graph(deps, checkpointer=create_memory_checkpointer(), store=InMemoryStore())
        if args.question:
            await ask(graph, args.question, context)
            return
        print(f"Northwind knowledge assistant. Role: {context.role.value}. Type 'exit' to quit.\n")
        while True:
            question = await asyncio.to_thread(input, "You: ")
            if question.strip().lower() in {"exit", "quit"}:
                break
            if question.strip():
                await ask(graph, question.strip(), context)


def main() -> int:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--role", choices=[role.value for role in Role], default=Role.ANALYST.value)
    parser.add_argument("--user", default="cli-user")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging("WARNING", settings.log_format)
    configure_tracing(settings)
    try:
        asyncio.run(run(args))
    except AppError as exc:
        print(f"Failed: {exc.message}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        wait_for_all_tracers()
    return 0


if __name__ == "__main__":
    sys.exit(main())
