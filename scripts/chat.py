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

from langchain_core.messages import AIMessageChunk
from langchain_core.tracers.langchain import wait_for_all_tracers

from app.agents.graph import RESPONSE, build_graph, create_memory_checkpointer, open_agent_dependencies
from app.agents.state import AgentContext, new_turn
from app.auth.rbac import Role
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import setup_logging
from app.observability.tracing import configure_tracing, run_config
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
    if kind == "degraded":
        return f"[{node}] DEGRADED: {event['reason']}"
    return f"[{node}] {kind}"


async def ask(graph, question: str, context: AgentContext) -> None:
    config = run_config("chat_turn", user_id=context.user_id, role=context.role.value, session_id=context.session_id, tags=["cli"])
    config["configurable"] = {"thread_id": context.session_id}

    streamed_answer = False
    async for mode, chunk in graph.astream(
        new_turn(question), config=config, context=context, stream_mode=["custom", "messages"]
    ):
        if mode == "custom":
            prefix = "\n" if streamed_answer else ""
            print(f"{prefix}{GREY}  · {describe(chunk)}{RESET}", flush=True)
        elif mode == "messages":
            message, metadata = chunk
            if metadata.get("langgraph_node") == RESPONSE and isinstance(message, AIMessageChunk) and message.content:
                if not streamed_answer:
                    print("\nAssistant: ", end="")
                    streamed_answer = True
                print(message.content, end="", flush=True)

    state = (await graph.aget_state(config)).values
    if not streamed_answer:  # fixed messages are not streamed by an LLM
        print(f"\nAssistant: {state['answer']}")
    print()
    if state.get("citations"):
        print("Sources:")
        for citation in state["citations"]:
            mark = "✓" if citation.verified else "✗ not among retrieved sources"
            print(f"  {mark} [{citation.doc_id}: {citation.section}] {citation.title or ''}")
    print()


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    context = AgentContext(user_id=args.user, role=Role(args.role), session_id=uuid.uuid4().hex)
    async with open_agent_dependencies(settings) as deps:
        graph = build_graph(deps, checkpointer=create_memory_checkpointer())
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
