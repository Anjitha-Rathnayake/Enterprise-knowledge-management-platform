"""Agent activity events, streamed live to the UI's activity panel.

Agents call emit_event() at each important step (plan made, tool called, retrieval done,
answer validated, ...). LangGraph delivers these on its "custom" stream, next to the
"updates" stream (which node just finished) and the "messages" stream (answer tokens).

Events are for transparency only: if nothing is listening (e.g. in tests, or when the graph
is called without streaming), emit_event() does nothing.

Event shape: {"type": "tool_call", "node": "retrieval_agent", "time": "...", ...details}
"""

from datetime import UTC, datetime
from typing import Any

from langgraph.config import get_stream_writer


def emit_event(event_type: str, node: str, **details: Any) -> None:
    try:
        writer = get_stream_writer()
    except RuntimeError:  # called outside a running graph
        return
    writer(
        {
            "type": event_type,
            "node": node,
            "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
            **details,
        }
    )
