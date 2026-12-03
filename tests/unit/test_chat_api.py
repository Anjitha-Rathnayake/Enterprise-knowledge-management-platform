"""Tests for the chat API: streaming events, errors, sessions and who may see what."""

import json

import pytest
from langchain_core.runnables import RunnableLambda

from tests.conftest import make_settings
from tests.fakes import Harness

VIEWER = {"X-User-Id": "viewer.demo"}
ANALYST = {"X-User-Id": "analyst.demo"}


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """Turn a text/event-stream body into (event, data) pairs, skipping keep-alive comments."""
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.split("\n") if ": " in line and not line.startswith(":"))
        if "event" in fields:
            events.append((fields["event"], json.loads(fields.get("data", "null"))))
    return events


@pytest.fixture
def harness() -> Harness:
    return Harness()


@pytest.fixture
def app(app, harness):
    app.state.agent_graph = harness.graph
    return app


async def test_stream_sends_events_in_order(client):
    response = await client.post("/chat/stream", json={"message": "What caused the outage?"}, headers=VIEWER)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "session" and names[-2:] == ["final", "done"]
    assert "activity" in names and "token" in names
    completed = [data["node"] for name, data in events if name == "node_completed"]
    assert completed == ["supervisor", "retrieval_agent", "response_agent"]

    final = dict(events)["final"]
    assert "".join(data["text"] for name, data in events if name == "token") == final["answer"]
    assert final["citations"][0]["verified"] is True
    assert final["sources"][0]["citation"] == "[INC-2026-014-RCA: Root Cause]"


async def test_role_comes_from_the_authenticated_user(client, harness):
    await client.post("/chat", json={"message": "What caused the outage?"}, headers=ANALYST)

    assert {call["role"] for call in harness.retriever.calls} == {"analyst"}


async def test_non_streaming_chat_returns_full_answer(client):
    response = await client.post("/chat", json={"message": "What caused the outage?"}, headers=VIEWER)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"].endswith("[INC-2026-014-RCA: Root Cause].")
    assert body["intent"] == "knowledge_question"


async def test_unknown_user_is_rejected_before_streaming(client):
    response = await client.post("/chat/stream", json={"message": "hi"}, headers={"X-User-Id": "mallory"})

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "NOT_AUTHENTICATED"


async def test_header_login_is_disabled_in_production(client, use_settings):
    use_settings(app_env="production")

    response = await client.post("/chat", json={"message": "hi"}, headers=VIEWER)

    assert response.status_code == 401


@pytest.mark.parametrize(
    "body",
    [{"message": "   "}, {"message": "x" * 2001}, {"message": "hi", "role": "administrator"}, {"message": "hi", "session_id": "../etc"}],
)
async def test_invalid_requests_are_rejected(client, body):
    response = await client.post("/chat/stream", json=body, headers=VIEWER)

    assert response.status_code == 422


async def test_assistant_unavailable_gives_503(client, app):
    app.state.agent_graph = None

    response = await client.post("/chat/stream", json={"message": "hi"}, headers=VIEWER)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "ASSISTANT_UNAVAILABLE"


async def test_failure_during_stream_becomes_error_event(client, app):
    def crash(_):
        raise RuntimeError("secret internal detail")

    app.state.agent_graph = Harness(supervisor=RunnableLambda(crash)).graph

    response = await client.post("/chat/stream", json={"message": "hi"}, headers=VIEWER)

    events = parse_sse(response.text)
    assert [name for name, _ in events][-2:] == ["error", "done"]
    assert dict(events)["error"]["code"] == "INTERNAL_ERROR"
    assert "secret internal detail" not in response.text


async def test_conversation_history_is_kept_per_session(client):
    first = await client.post("/chat", json={"message": "What caused the outage?"}, headers=VIEWER)
    session_id = first.json()["session_id"]
    await client.post("/chat", json={"message": "Who fixed it?", "session_id": session_id}, headers=VIEWER)

    history = await client.get(f"/chat/sessions/{session_id}", headers=VIEWER)

    assert [m["role"] for m in history.json()["messages"]] == ["user", "assistant", "user", "assistant"]


async def test_users_cannot_read_each_others_sessions(client):
    first = await client.post("/chat", json={"message": "What caused the outage?"}, headers=VIEWER)
    session_id = first.json()["session_id"]

    response = await client.get(f"/chat/sessions/{session_id}", headers=ANALYST)

    assert response.status_code == 404


async def test_me_returns_user_and_role(client):
    response = await client.get("/chat/me", headers=ANALYST)

    assert response.json()["role"] == "analyst"
    assert response.json()["access_levels"] == ["internal", "confidential"]


def test_main_model_cannot_use_up_the_whole_chat_time():
    """A stuck main model must fail early enough for the fallback model to still answer."""
    settings = make_settings()
    main_model_worst_case = (1 + settings.llm_max_retries) * settings.llm_timeout_seconds
    assert main_model_worst_case <= settings.chat_timeout_seconds / 2
