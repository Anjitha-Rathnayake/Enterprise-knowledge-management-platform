"""Shared pytest fixtures.

Tests never read the real .env: each test builds its own Settings, so results do not
depend on whose machine runs them, and no real API keys are needed.
"""

import os
from collections.abc import AsyncIterator, Callable

# Tests must never send traces to LangSmith. Environment variables take priority over .env,
# so this switches tracing off even though the developer's .env turns it on.
os.environ["LANGSMITH_TRACING"] = "false"

import httpx  # noqa: E402  (imports after the environment is set on purpose)
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from app.auth.security import create_access_token
from app.auth.users import get_user
from app.core.config import Settings, get_settings
from app.main import create_app


TEST_JWT_SECRET = SecretStr("test-only-jwt-secret-0123456789abcdef")


def make_settings(**overrides: object) -> Settings:
    """Settings with no API keys unless a test passes them in."""
    defaults = {"app_env": "test", "jwt_secret": TEST_JWT_SECRET}
    return Settings(_env_file=None, **(defaults | overrides))  # type: ignore[arg-type]


@pytest.fixture
def app() -> FastAPI:
    application = create_app()
    # A zero-argument lambda: FastAPI would treat make_settings' **overrides as query params.
    application.dependency_overrides[get_settings] = lambda: make_settings()
    return application


@pytest.fixture
def use_settings(app: FastAPI) -> Callable[..., None]:
    """Let a test choose its settings, e.g. use_settings(llm_api_key=SecretStr("x"))."""

    def _use(**overrides: object) -> None:
        app.dependency_overrides[get_settings] = lambda: make_settings(**overrides)

    return _use


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    # raise_app_exceptions=False: let the app's own error handling produce the response,
    # exactly as a real client would see it.
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client


ALL_KEYS = {
    "llm_api_key": SecretStr("test-llm-key"),
    "pinecone_api_key": SecretStr("test-pinecone-key"),
    "langsmith_api_key": SecretStr("test-langsmith-key"),
}


def auth_headers(user_id: str, **settings_overrides: object) -> dict[str, str]:
    """Headers with a valid login token for a demo user, signed with the test settings."""
    user = get_user(user_id)
    assert user is not None, f"unknown demo user {user_id}"
    token, _ = create_access_token(user, make_settings(**settings_overrides))
    return {"Authorization": f"Bearer {token}"}
