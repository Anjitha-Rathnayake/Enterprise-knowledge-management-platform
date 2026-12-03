"""Tests for the Streamlit frontend: the API client, the turn state and the page itself."""

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
import streamlit as st
from starlette.testclient import TestClient
from streamlit.proto.TextInput_pb2 import TextInput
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

    transport = httpx.MockTransport(forward)
    login = ApiClient("http://testserver", transport=transport).login("analyst.demo", "Analyst#2026")
    client = ApiClient("http://testserver", login["access_token"], transport=transport)

    turn = TurnState("What caused the outage?")
    for event in client.stream_chat(turn.question):
        turn.apply(event)

    assert turn.finished and turn.error is None
    assert turn.answer.endswith("[INC-2026-014-RCA: Root Cause].")
    # A knowledge question goes through retrieval, so the research agent is skipped.
    assert turn.node_status == {"supervisor": "done", "retrieval_agent": "done", "research_agent": "skipped",
                                "tool_executor": "skipped",
                                "response_agent": "done", "validator": "done", "memory_agent": "done"}
    assert turn.citations[0]["verified"] is True
    assert turn.last("tool_call")["tool"] == "knowledge_search"
    assert client.me()["access_levels"] == ["internal", "confidential"]

    with pytest.raises(ApiError, match="Wrong user ID or password"):
        ApiClient("http://testserver", transport=transport).login("analyst.demo", "wrong")


def test_client_sends_the_login_token():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("Authorization")
        return httpx.Response(200, json={"user_id": "x"})

    ApiClient("http://api", "abc.def.ghi", transport=httpx.MockTransport(handler)).me()

    assert seen["auth"] == "Bearer abc.def.ghi"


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


USER = {
    "user_id": "analyst.demo", "display_name": "Anuki", "role": "analyst", "department": "it_ops",
    "access_levels": ["internal", "confidential"], "allowed_tools": ["document_research", "knowledge_search", "python_analysis"],
}


class FakeApi:
    """Replaces the HTTP calls with canned answers and records what the page sent."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str | None]] = []
        self.chat_events: Callable[[], list[StreamEvent]] = events_for_greeting
        self.chat_error: ApiError | None = None
        self.conversations = [
            {"session_id": "old-session-1", "title": "Leave policy", "created_at": "2026-12-01T09:00:00+00:00",
             "updated_at": "2026-12-01T09:05:00+00:00", "turns": 1},
        ]
        self.history = {"old-session-1": [
            {"role": "user", "content": "How many days of annual leave?", "citations": []},
            {"role": "assistant", "content": "14 days [POL-LEAVE-006: Leave Types].",
             "citations": [{"doc_id": "POL-LEAVE-006", "section": "Leave Types", "verified": True}]},
        ]}
        self.memories = [{"memory_id": "a" * 32, "text": "Works in the payments team", "created_at": "2026-12-01"}]

    def install(self, monkeypatch) -> None:
        api = self

        def login(self, username, password):
            if (username, password) != ("analyst.demo", "Analyst#2026"):
                raise ApiError("Wrong user ID or password.", "NOT_AUTHENTICATED", 401)
            return {"access_token": "token-1", "expires_in": 3600, "user": USER}

        def stream_chat(self, message, session_id=None):
            api.sent.append((message, session_id))
            if api.chat_error:
                raise api.chat_error
            yield from api.chat_events()

        def get_conversation(self, session_id):
            return {"session_id": session_id, "messages": api.history[session_id]}

        def delete_conversation(self, session_id):
            api.conversations = [c for c in api.conversations if c["session_id"] != session_id]

        def delete_memory(self, memory_id):
            api.memories = [m for m in api.memories if m["memory_id"] != memory_id]

        # Every HTTP call the page makes is faked: tests never reach a real server.
        monkeypatch.setattr(ApiClient, "list_conversations", lambda self: api.conversations)
        monkeypatch.setattr(ApiClient, "get_conversation", get_conversation)
        monkeypatch.setattr(ApiClient, "delete_conversation", delete_conversation)
        monkeypatch.setattr(ApiClient, "list_memories", lambda self: api.memories)
        monkeypatch.setattr(ApiClient, "delete_memory", delete_memory)
        monkeypatch.setattr(ApiClient, "login", login)
        monkeypatch.setattr(ApiClient, "readiness", lambda self: {"status": "ready", "checks": {"agents_ready": True}})
        monkeypatch.setattr(ApiClient, "stream_chat", stream_chat)


@pytest.fixture
def fake_api(monkeypatch) -> FakeApi:
    api = FakeApi()
    api.install(monkeypatch)
    return api


@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def sign_in(page: AppTest, username: str = "analyst.demo", password: str = "Analyst#2026") -> AppTest:
    page.text_input[0].input(username)
    page.text_input[1].input(password)
    return page.button[0].click().run()


def signed_in_page() -> AppTest:
    page = AppTest.from_file(APP_FILE, default_timeout=30).run()
    return sign_in(page)


def test_page_asks_to_sign_in_first(fake_api):
    page = AppTest.from_file(APP_FILE, default_timeout=30).run()

    assert not page.exception
    assert len(page.chat_input) == 0  # no chat before signing in
    assert [t.label for t in page.text_input] == ["User ID", "Password"]
    assert page.text_input[1].proto.type == TextInput.Type.PASSWORD  # typed characters are hidden


def test_wrong_password_shows_an_error(fake_api):
    page = AppTest.from_file(APP_FILE, default_timeout=30).run()

    sign_in(page, password="nope")

    assert "Wrong user ID or password." in page.error[0].value
    assert len(page.chat_input) == 0


def test_page_chats_and_explains_the_turn(fake_api):
    page = signed_in_page()
    assert not page.exception
    assert "Anuki" in page.sidebar.markdown[0].value

    page.chat_input[0].set_value("hello").run()
    page.chat_input[0].set_value("and again?").run()

    assert not page.exception
    assert [m.name for m in page.chat_message] == ["user", "assistant", "user", "assistant"]
    assert page.chat_message[1].markdown[0].value == "Hello!"
    assert fake_api.sent == [("hello", None), ("and again?", "s1")]  # second turn continues the session
    shown = " ".join(m.value for m in page.markdown)
    assert "Retrieval agent" in shown and "⏭️" in shown  # pipeline, with search skipped
    assert not page.chat_input[0].disabled  # enabled again once the answer is done


def test_rate_limit_is_shown_in_the_chat(fake_api):
    fake_api.chat_error = ApiError("Too many requests. Please wait 2 seconds and try again.", "RATE_LIMITED", 429)
    page = signed_in_page()

    page.chat_input[0].set_value("hello").run()

    assert "Please wait 2 seconds" in page.chat_message[1].error[0].value


def test_expired_session_returns_to_sign_in(fake_api):
    fake_api.chat_error = ApiError("Your session has expired. Please sign in again.", "NOT_AUTHENTICATED", 401)
    page = signed_in_page()

    page.chat_input[0].set_value("hello").run()

    assert len(page.chat_input) == 0
    assert "session has expired" in page.warning[0].value


def test_sign_out_forgets_the_user(fake_api):
    page = signed_in_page()

    page.sidebar.button[0].click().run()  # "Sign out"

    assert len(page.chat_input) == 0
    assert page.session_state.token is None


def test_past_conversation_can_be_reopened(fake_api):
    page = signed_in_page()

    page.sidebar.button(key="conversation_old-session-1").click().run()

    assert [m.name for m in page.chat_message] == ["user", "assistant"]
    assert "14 days" in page.chat_message[1].markdown[0].value
    assert page.session_state.session_id == "old-session-1"
    assert "earlier session" in " ".join(c.value for c in page.caption)  # activity panel explains


def test_current_conversation_can_be_deleted(fake_api):
    page = signed_in_page()
    page.sidebar.button(key="conversation_old-session-1").click().run()

    page.sidebar.button[3].click().run()  # Sign out, New conversation, the conversation, Delete

    assert fake_api.conversations == []
    assert page.session_state.session_id is None
    assert len(page.chat_message) == 0


def test_memories_are_listed_and_can_be_forgotten(fake_api):
    page = signed_in_page()
    assert "Works in the payments team" in " ".join(m.value for m in page.sidebar.markdown)

    page.sidebar.button(key="forget_" + "a" * 32).click().run()

    assert fake_api.memories == []
    assert "Works in the payments team" not in " ".join(m.value for m in page.sidebar.markdown)


def test_page_works_without_the_api(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9")  # nothing listens there
    page = AppTest.from_file(APP_FILE, default_timeout=30).run()

    sign_in(page)

    assert not page.exception
    assert "Cannot reach the assistant" in page.error[0].value


def test_outdated_api_is_explained():
    """Seen for real: an old API server still running on the same port answered 404."""
    client = fake_backend(lambda request: httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "Not Found"}}))

    with pytest.raises(ApiError, match="older version") as error:
        client.me()

    assert error.value.code == "API_OUTDATED"


def test_research_events_have_readable_lines():
    from frontend.components.activity_panel import describe

    split = describe({"type": "research_split", "chars": 9000, "limit": 6000, "halves": [["A-001"], ["B-001"]]})
    failed = describe({"type": "research_batch", "status": "failed", "depth": 1, "documents": ["A-001"]})
    done = describe({"type": "research_done", "read": ["A-001"], "selected": ["A-001", "B-001"], "llm_calls": 3,
                     "max_depth": 1})

    assert "split in half (A-001 | B-001)" in split
    assert "Could not read" in failed
    assert "read 1 of 2 chosen documents in 3 LLM calls, depth 1" in done
