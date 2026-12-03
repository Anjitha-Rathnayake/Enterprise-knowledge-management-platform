"""Calls the FastAPI backend and reads the streamed events.

The UI only talks to the backend over HTTP, never imports the agents directly. So the UI and
the API can run in separate containers, and the UI sees exactly what any other client sees.

No Streamlit code here, so it can be tested on its own.
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx

# Answers can take a while (several LLM calls), but the stream sends a keep-alive ping every
# few seconds, so a long read timeout only triggers if the backend really stopped responding.
STREAM_TIMEOUT = httpx.Timeout(connect=5.0, read=150.0, write=10.0, pool=5.0)
QUICK_TIMEOUT = httpx.Timeout(5.0)


@dataclass(frozen=True)
class StreamEvent:
    event: str
    data: dict[str, Any]


class ApiError(Exception):
    """A problem talking to the backend, with a message that is safe to show to the user."""

    def __init__(self, message: str, code: str = "API_ERROR", status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


def parse_sse(lines: Iterable[str]) -> Iterator[StreamEvent]:
    """Turn the lines of a text/event-stream into events.

    The format: "event: <name>" and "data: <json>" lines, a blank line ends an event, and
    lines starting with ":" are comments (keep-alive pings), which are skipped.
    """
    event, data_lines = "message", []
    for line in lines:
        if line == "":
            if data_lines:
                yield StreamEvent(event, json.loads("\n".join(data_lines)))
            event, data_lines = "message", []
        elif line.startswith(":"):
            continue
        else:
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                event = value
            elif field == "data":
                data_lines.append(value)
    if data_lines:  # stream ended without a final blank line
        yield StreamEvent(event, json.loads("\n".join(data_lines)))


def _error_from_response(response: httpx.Response) -> ApiError:
    """Use the backend's own error message ({"error": {"code", "message"}}) when there is one."""
    try:
        error = response.json()["error"]
        return ApiError(error["message"], error["code"], response.status_code)
    except (ValueError, KeyError, TypeError):
        return ApiError(f"The assistant returned an unexpected response ({response.status_code}).", status_code=response.status_code)


class ApiClient:
    def __init__(self, base_url: str, token: str | None = None, transport: httpx.BaseTransport | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        # The login token from POST /auth/login, sent with every request.
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.transport = transport  # tests pass a fake transport

    def _client(self, timeout: httpx.Timeout) -> httpx.Client:
        return httpx.Client(base_url=self.base_url, headers=self.headers, timeout=timeout, transport=self.transport)

    def _request(self, method: str, path: str) -> Any:
        """A quick request. Returns the JSON body (None for "204 No Content")."""
        try:
            with self._client(QUICK_TIMEOUT) as client:
                response = client.request(method, path)
        except httpx.HTTPError as exc:
            raise ApiError("Cannot reach the assistant service. Is the API running?", "API_UNREACHABLE") from exc
        if response.status_code >= 300:
            raise _error_from_response(response)
        return None if response.status_code == 204 else response.json()

    def _get(self, path: str) -> Any:
        return self._request("GET", path)

    # --- Conversations (short-term memory) ---

    def list_conversations(self) -> list[dict[str, Any]]:
        return self._get("/chat/sessions")

    def get_conversation(self, session_id: str) -> dict[str, Any]:
        return self._get(f"/chat/sessions/{session_id}")

    def delete_conversation(self, session_id: str) -> None:
        self._request("DELETE", f"/chat/sessions/{session_id}")

    # --- What the assistant remembers about me (long-term memory) ---

    def list_memories(self) -> list[dict[str, Any]]:
        return self._get("/memory")

    def delete_memory(self, memory_id: str) -> None:
        self._request("DELETE", f"/memory/{memory_id}")

    def forget_everything(self) -> int:
        return self._request("DELETE", "/memory")["deleted"]

    def readiness(self) -> dict[str, Any]:
        return self._get("/health/ready")

    def login(self, username: str, password: str) -> dict[str, Any]:
        """Returns {"access_token", "expires_in", "user"}; ApiError with the reason if refused."""
        try:
            with self._client(QUICK_TIMEOUT) as client:
                response = client.post("/auth/login", json={"username": username, "password": password})
        except httpx.HTTPError as exc:
            raise ApiError("Cannot reach the assistant service. Is the API running?", "API_UNREACHABLE") from exc
        if response.status_code == 404:
            raise self._outdated()
        if response.status_code != 200:
            raise _error_from_response(response)
        return response.json()

    def _outdated(self) -> ApiError:
        return ApiError(
            f"The API at {self.base_url} is an older version without these endpoints. "
            "Stop every running API server and start it again.",
            "API_OUTDATED",
            404,
        )

    def me(self) -> dict[str, Any]:
        try:
            return self._get("/auth/me")
        except ApiError as exc:
            if exc.status_code == 404:  # something answers, but without the auth endpoints
                raise self._outdated() from exc
            raise

    def stream_chat(self, message: str, session_id: str | None = None) -> Iterator[StreamEvent]:
        """Ask a question and yield the events as they arrive.

        Problems before streaming starts (not signed in or session expired: 401, too many
        messages: 429, invalid message: 422, assistant down: 503) raise ApiError. Problems during streaming arrive as an "error" event from the
        backend; a lost connection is turned into one too, so the UI handles both the same way.
        """
        body: dict[str, Any] = {"message": message}
        if session_id:
            body["session_id"] = session_id
        try:
            with self._client(STREAM_TIMEOUT) as client, client.stream("POST", "/chat/stream", json=body) as response:
                if response.status_code != 200:
                    response.read()
                    raise _error_from_response(response)
                yield from parse_sse(response.iter_lines())
        except httpx.HTTPError:
            yield StreamEvent(
                "error",
                {"code": "CONNECTION_LOST", "message": "The connection to the assistant was lost. Please try again."},
            )
            yield StreamEvent("done", {})
