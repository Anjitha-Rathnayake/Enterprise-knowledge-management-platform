"""Tests for the Streamlit frontend: the API client, the turn state and the page itself."""

from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import streamlit as st
from starlette.testclient import TestClient
from streamlit.testing.v1 import AppTest

from frontend.api_client import ApiClient, ApiError, StreamEvent, parse_sse
from frontend.turn import TurnState
from tests.fakes import Harness

APP_FILE = str(Path(__file__).resolve().parents[2] / "frontend" / "streamlit_app.py")


# --- Reading the event stream -----------------------------------------------------------


def test_parse_sse_reads_events_and_skips_keep_alive_comments():
    lines = ["event: session", 'data: {"session_id": "abc"}', "", ": ping", "", "event: token", 'data: {"text": "Hi"}', ""]

    events = list(parse_sse(lines))

    assert events == [StreamEvent("session", {"session_id": "abc"}), StreamEvent("token", {"text": "Hi"})]


def test_parse_sse_keeps_last_event_without_trailing_blank_line():
    assert list(parse_sse(["event: done", "data: {}"])) == [StreamEvent("done", {})]


def fake_backend(handler) -> ApiClient:
    return ApiClient("http://api", "viewer.demo", transport=httpx.MockTransport(handler))


def test_client_shows_the_backends_own_error_message():
    client = fake_backend(
        lambda request: httpx.Response(401, json={"error": {"code": "NOT_AUTHENTICATED", "message": "Unknown user."}})
    )

    with pytest.raises(ApiError) as error:
        list(client.stream_chat("hi"))

    assert (error.value.code, error.value.message, error.value.status_code) == ("NOT_AUTHENTICATED", "Unknown user.", 401)


def test_lost_connection_becomes_an_error_event():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    events = list(fake_backend(refuse).stream_chat("hi"))

    assert [e.event for e in events] == ["error", "done"]
    assert events[0].data["code"] == "CONNECTION_LOST"


def test_unreachable_api_gives_a_clear_message():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(ApiError, match="Cannot reach the assistant"):
        fake_backend(refuse).me()


def test_client_reads_the_real_api_stream(app):
    """The UI's client against the real FastAPI app, with fake LLMs and retriever."""
    harness = Harness()
    app.state.agent_graph = harness.graph
    # TestClient runs the ASGI app in a background thread. Forwarding each request to it gives
    # the synchronous ApiClient the real response bytes (the whole stream at once).
    server = TestClient(app)

    def forward(request: httpx.Request) -> httpx.Response:
        response = server.request(request.method, request.url.path, headers=request.headers, content=request.content)
        return httpx.Response(response.status_code, headers=response.headers, content=response.content)

    client = ApiClient("http://testserver", "analyst.demo", transport=httpx.MockTransport(forward))

    turn = TurnState("What caused the outage?")
    for event in client.stream_chat(turn.question):
        turn.apply(event)

    assert turn.finished and turn.error is None
    assert turn.answer.endswith("[INC-2026-014-RCA: Root Cause].")
    assert turn.node_status == {"supervisor": "done", "retrieval_agent": "done", "response_agent": "done"}
    assert turn.citations[0]["verified"] is True
    assert turn.last("tool_call")["tool"] == "knowledge_search"
    assert client.me()["access_levels"] == ["internal", "confidential"]


# --- Turn state -------------------------------------------------------------------------


def events_for_greeting() -> list[StreamEvent]:
    """A turn where the supervisor decides no search is needed."""
    return [
        StreamEvent("session", {"session_id": "s1"}),
        StreamEvent("activity", {"type": "node_started", "node": "supervisor"}),
        StreamEvent("activity", {"type": "plan_ready", "node": "supervisor", "intent": "conversational"}),
        StreamEvent("node_completed", {"node": "supervisor"}),
        StreamEvent("activity", {"type": "node_started", "node": "response_agent"}),
        StreamEvent("token", {"text": "Hello"}),
        StreamEvent("token", {"text": "!"}),
        StreamEvent("node_completed", {"node": "response_agent"}),
        StreamEvent("final", {"answer": "Hello!", "citations": [], "sources": []}),
        StreamEvent("done", {}),
    ]


def test_turn_tracks_nodes_tokens_and_skipped_agents():
    turn = TurnState("hello")
    for event in events_for_greeting()[:6]:
        turn.apply(event)

    assert turn.active_node == "response_agent"
    assert turn.answer == "Hello"  # streamed so far

    for event in events_for_greeting()[6:]:
        turn.apply(event)

    assert turn.answer == "Hello!"
    assert turn.node_status["retrieval_agent"] == "skipped"
    assert turn.session_id == "s1" and turn.finished


def test_turn_lists_degraded_behaviour_but_not_normal_fixed_answers():
    turn = TurnState("q")
    turn.apply(StreamEvent("activity", {"type": "degraded", "node": "supervisor", "reason": "Supervisor LLM failed"}))
    turn.apply(StreamEvent("activity", {"type": "response_done", "node": "response_agent", "mode": "fixed_message", "reason": "llm_unavailable"}))
    assert len(turn.degraded_reasons) == 2

    out_of_scope = TurnState("q")
    out_of_scope.apply(StreamEvent("activity", {"type": "response_done", "mode": "fixed_message", "reason": "out_of_scope"}))
    assert out_of_scope.degraded_reasons == []


def test_failed_turn_does_not_mark_agents_as_skipped():
    turn = TurnState("q")
    turn.apply(StreamEvent("error", {"code": "INTERNAL_ERROR", "message": "Something went wrong."}))
    turn.apply(StreamEvent("done", {}))

    assert set(turn.node_status.values()) == {"waiting"}


# --- The Streamlit page -----------------------------------------------------------------


@pytest.fixture
def fake_api(monkeypatch) -> list[tuple[str, str | None]]:
    """Replace the HTTP calls with canned answers; returns the questions the page sent."""
    sent: list[tuple[str, str | None]] = []
    user = {"user_id": "analyst.demo", "display_name": "Anuki", "role": "analyst", "department": "it_ops", "access_levels": ["internal", "confidential"]}
    ready = {"status": "ready", "checks": {"agents_ready": True}, "missing_configuration": []}

    def stream_chat(self, message: str, session_id: str | None = None) -> Iterator[StreamEvent]:
        sent.append((message, session_id))
        yield from events_for_greeting()

    monkeypatch.setattr(ApiClient, "me", lambda self: user)
    monkeypatch.setattr(ApiClient, "readiness", lambda self: ready)
    monkeypatch.setattr(ApiClient, "stream_chat", stream_chat)
    return sent


@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_page_chats_and_explains_the_turn(fake_api):
    page = AppTest.from_file(APP_FILE, default_timeout=30).run()
    assert not page.exception

    page.chat_input[0].set_value("hello").run()
    page.chat_input[0].set_value("and again?").run()

    assert not page.exception
    assert [m.name for m in page.chat_message] == ["user", "assistant", "user", "assistant"]
    assert page.chat_message[1].markdown[0].value == "Hello!"
    assert fake_api == [("hello", None), ("and again?", "s1")]  # second turn continues the session
    shown = " ".join(m.value for m in page.markdown)
    assert "Retrieval agent" in shown and "⏭️" in shown  # pipeline, with search skipped


def test_page_works_without_the_api(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9")  # nothing listens there

    page = AppTest.from_file(APP_FILE, default_timeout=30).run()

    assert not page.exception
    assert "Cannot reach the assistant" in page.sidebar.error[0].value
    assert page.chat_input[0].disabled


def test_outdated_api_is_explained():
    """Seen for real: an old API server still running on the same port answered 404."""
    client = fake_backend(lambda request: httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "Not Found"}}))

    with pytest.raises(ApiError, match="older version") as error:
        client.me()

    assert error.value.code == "API_OUTDATED"
