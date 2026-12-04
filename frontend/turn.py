"""Collects the events of one chat turn into one object the UI can draw.

Events arrive one at a time while the agents work. TurnState.apply() updates the state for
each event; the chat window and the activity panel then simply draw the current state. The
same object is kept in the session afterwards, so earlier turns can be inspected too.

No Streamlit code here, so it can be tested on its own.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

from frontend.api_client import StreamEvent

# The agents in the order they run, with the names shown in the UI.
PIPELINE: dict[str, str] = {
    "supervisor": "Supervisor",
    "retrieval_agent": "Retrieval agent",
    "research_agent": "Research agent",
    "tool_executor": "Tool agent",
    "response_agent": "Response agent",
    "validator": "Validator",
    "memory_agent": "Memory agent",
}

NodeStatus = Literal["waiting", "running", "done", "skipped"]


@dataclass
class TurnState:
    question: str
    session_id: str | None = None
    node_status: dict[str, NodeStatus] = field(default_factory=lambda: dict.fromkeys(PIPELINE, "waiting"))
    activity: list[dict[str, Any]] = field(default_factory=list)  # agent events, in order
    streamed_text: str = ""  # the answer as it arrives, token by token
    final: dict[str, Any] | None = None  # the finished answer with citations and sources
    error: dict[str, Any] | None = None
    finished: bool = False
    # True for turns reloaded from an earlier conversation: only the question, answer and
    # citations are kept, not the agents' activity.
    restored: bool = False

    @classmethod
    def from_history(cls, question: str, answer: dict[str, Any], session_id: str) -> "TurnState":
        """A finished turn rebuilt from GET /chat/sessions/{id} (a user and an assistant message)."""
        final = {"answer": answer.get("content", ""), "citations": answer.get("citations", []), "sources": []}
        return cls(question=question, session_id=session_id, final=final, finished=True, restored=True)

    def apply(self, event: StreamEvent) -> None:
        data = event.data
        if event.event == "session":
            self.session_id = data["session_id"]
        elif event.event == "activity":
            self.activity.append(data)
            if data.get("type") == "node_started" and data.get("node") in self.node_status:
                self.node_status[data["node"]] = "running"
        elif event.event == "node_completed":
            if data.get("node") in self.node_status:
                self.node_status[data["node"]] = "done"
        elif event.event == "token":
            self.streamed_text += data.get("text", "")
        elif event.event == "final":
            self.final = data
        elif event.event == "error":
            self.error = data
        elif event.event == "done":
            self.finished = True
            # Agents that never started were skipped by the supervisor's routing
            # (e.g. no search needed for "hello"). A failed turn leaves them as they were.
            if self.error is None:
                for node, status in self.node_status.items():
                    if status == "waiting":
                        self.node_status[node] = "skipped"

    # --- Read-only views used by the UI -------------------------------------------------

    @property
    def answer(self) -> str:
        """The final answer once known (citations cleaned up), else the text streamed so far."""
        if self.final:
            return self.final.get("answer", "")
        return self.streamed_text

    @property
    def active_node(self) -> str | None:
        return next((node for node, status in self.node_status.items() if status == "running"), None)

    @property
    def citations(self) -> list[dict[str, Any]]:
        return (self.final or {}).get("citations", [])

    @property
    def sources(self) -> list[dict[str, Any]]:
        return (self.final or {}).get("sources", [])

    def last(self, event_type: str) -> dict[str, Any] | None:
        """The most recent agent event of one type, e.g. last("plan_ready")."""
        return next((event for event in reversed(self.activity) if event.get("type") == event_type), None)

    @property
    def degraded_reasons(self) -> list[str]:
        """Every place where the assistant fell back to a safer, simpler behaviour."""
        reasons = [event["reason"] for event in self.activity if event.get("type") in {"degraded", "retrieval_retry"}]
        retrieval = self.last("retrieval_done")
        if retrieval and retrieval.get("status") == "failed":
            reasons.append("Search failed: no document collection could be searched")
        elif retrieval and retrieval.get("status") == "partial":
            reasons.append("Search was partial: some document collections could not be searched")
        response = self.last("response_done")
        if response and response.get("reason") in SERVICE_FAILURES:
            reasons.append(SERVICE_FAILURES[response["reason"]])
        return reasons


# Fixed answers caused by a failing service. "out_of_scope" and "no_relevant_sources" are
# also fixed answers, but they are correct behaviour, not degradation.
SERVICE_FAILURES = {
    "search_unavailable": "Document search was unavailable, so no answer could be grounded",
    "llm_unavailable": "The language model was unavailable, so a fixed message was shown",
}


def turns_from_history(messages: list[dict[str, Any]], session_id: str) -> list[TurnState]:
    """Pair each user message with the assistant's answer that follows it."""
    turns = []
    for question, answer in zip(messages[::2], messages[1::2], strict=False):
        if question.get("role") == "user" and answer.get("role") == "assistant":
            turns.append(TurnState.from_history(question["content"], answer, session_id))
    return turns
