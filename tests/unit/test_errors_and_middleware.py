"""Tests for error responses and the request ID middleware.

Extra routes are added to the test app to trigger each kind of failure.
"""

import pytest
from pydantic import BaseModel

from app.core.exceptions import LLMServiceError, RateLimitExceededError


class Question(BaseModel):
    text: str


@pytest.fixture
def app(app):
    @app.get("/_test/llm-down")
    async def llm_down():
        raise LLMServiceError(details={"provider_error": "upstream 502 with internal detail"})

    @app.get("/_test/rate-limited")
    async def rate_limited():
        raise RateLimitExceededError(retry_after_seconds=7)

    @app.get("/_test/bug")
    async def bug():
        raise RuntimeError("secret internal detail")

    @app.post("/_test/question")
    async def question(body: Question):
        return {"ok": True}

    return app


async def test_app_error_returns_standard_shape(client):
    response = await client.get("/_test/llm-down")

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "LLM_UNAVAILABLE"
    assert error["request_id"] == response.headers["X-Request-ID"]
    # Internal details go to the logs only.
    assert "internal detail" not in response.text


async def test_rate_limit_error_is_429(client):
    response = await client.get("/_test/rate-limited")

    assert response.status_code == 429
    assert response.json()["error"]["code"] == "RATE_LIMITED"
    assert response.headers["Retry-After"] == "7"  # tells the client how long to wait


async def test_unexpected_error_returns_generic_500_without_leaking(client):
    response = await client.get("/_test/bug")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "INTERNAL_ERROR"
    assert "secret internal detail" not in response.text
    assert "X-Request-ID" in response.headers


async def test_validation_error_lists_fields_without_echoing_values(client):
    response = await client.post("/_test/question", json={"text": 123, "extra": "ignore-me"})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert error["fields"][0]["field"] == "body.text"
    assert "123" not in response.text


async def test_unknown_url_uses_standard_error_shape(client):
    response = await client.get("/does-not-exist")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


async def test_safe_incoming_request_id_is_kept(client):
    response = await client.get("/health", headers={"X-Request-ID": "abc-123"})

    assert response.headers["X-Request-ID"] == "abc-123"


async def test_unsafe_incoming_request_id_is_replaced(client):
    response = await client.get("/health", headers={"X-Request-ID": "bad id\nfake log line"})

    request_id = response.headers["X-Request-ID"]
    assert request_id != "bad id\nfake log line"
    assert len(request_id) == 32  # a new uuid4 hex
