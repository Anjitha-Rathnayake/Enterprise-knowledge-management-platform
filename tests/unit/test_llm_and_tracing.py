"""Tests for the LLM fallback chain and tracing setup, using fake models instead of Groq."""

import groq
import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from app.core.exceptions import LLMServiceError
from app.llm import client as llm_client
from app.observability.tracing import configure_tracing, run_config
from app.retrieval.hybrid import _trace_outputs
from app.retrieval.models import RetrievedChunk, SearchResult
from tests.conftest import make_settings


def groq_connection_error() -> groq.APIConnectionError:
    return groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com/test"))


def failing_model(_input):
    raise groq_connection_error()


@pytest.fixture
def fake_models(monkeypatch):
    """Replace real Groq models: the main model fails or answers, the fallback answers."""

    def install(primary_fails: bool, fallback_fails: bool = False):
        def fake_create(settings, model, *, streaming=False):
            is_primary = model == settings.llm_model
            if (is_primary and primary_fails) or (not is_primary and fallback_fails):
                return RunnableLambda(failing_model)
            return FakeListChatModel(responses=[f"answer from {model}"])

        monkeypatch.setattr(llm_client, "create_chat_model", fake_create)

    return install


def settings_with_key():
    return make_settings(llm_api_key=SecretStr("test"))


async def test_main_model_answers_when_healthy(fake_models):
    fake_models(primary_fails=False)
    llm = llm_client.build_llm(settings_with_key())

    reply = await llm_client.ainvoke_llm(llm, "hi")

    assert reply.content == "answer from openai/gpt-oss-120b"


async def test_fallback_model_answers_when_main_model_fails(fake_models):
    fake_models(primary_fails=True)
    llm = llm_client.build_llm(settings_with_key())

    reply = await llm_client.ainvoke_llm(llm, "hi")

    assert reply.content == "answer from openai/gpt-oss-20b"


async def test_both_models_failing_raises_llm_service_error(fake_models):
    fake_models(primary_fails=True, fallback_fails=True)
    llm = llm_client.build_llm(settings_with_key())

    with pytest.raises(LLMServiceError) as error:
        await llm_client.ainvoke_llm(llm, "hi")
    assert error.value.status_code == 503


def test_missing_api_key_gives_clear_error():
    with pytest.raises(LLMServiceError, match="LLM_API_KEY"):
        llm_client.build_llm(make_settings())


def test_tools_and_structured_output_cannot_be_combined():
    with pytest.raises(ValueError):
        llm_client.build_llm(settings_with_key(), tools=[object()], structured_output=SearchResult)


def test_real_chat_model_gets_settings():
    model = llm_client.create_chat_model(settings_with_key(), "openai/gpt-oss-120b")

    assert model.model_name == "openai/gpt-oss-120b"
    assert model.temperature == 0.1
    assert model.max_retries == 1
    assert model.reasoning_effort == "low"


def test_tracing_is_off_without_key(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert configure_tracing(make_settings(langsmith_tracing=True)) is False
    assert __import__("os").environ["LANGSMITH_TRACING"] == "false"


def test_tracing_exports_settings_to_environment(monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
        monkeypatch.delenv(name, raising=False)
    settings = make_settings(langsmith_tracing=True, langsmith_api_key=SecretStr("ls-key"), langsmith_project="demo")

    assert configure_tracing(settings) is True
    environ = __import__("os").environ
    assert (environ["LANGSMITH_TRACING"], environ["LANGSMITH_API_KEY"], environ["LANGSMITH_PROJECT"]) == (
        "true",
        "ls-key",
        "demo",
    )
    monkeypatch.setenv("LANGSMITH_TRACING", "false")  # restore: tests must not trace


def test_run_config_carries_user_role_and_session():
    config = run_config("chat", user_id="u1", role="analyst", session_id="s1", request_id="r1", tags=["api"])

    assert config["run_name"] == "chat"
    assert config["metadata"] == {"user_id": "u1", "role": "analyst", "session_id": "s1", "request_id": "r1"}
    assert config["tags"] == ["api", "role:analyst"]


def test_retrieval_trace_uses_langsmith_document_format():
    chunk = RetrievedChunk(
        chunk_id="INC-1#00", doc_id="INC-1", title="T", section="Root Cause", text="Pool exhausted.",
        document_type="incident_report", department="payments", access_level="internal",
        created_date="2026-01-01", source_path="x.md", score=0.5, dense_score=0.6, sparse_score=0.35,
    )
    result = SearchResult(query="q", chunks=[chunk], alpha=0.6, namespaces_searched=["internal"])

    traced = _trace_outputs(result)

    document = traced["documents"][0]
    assert document["page_content"] == "Pool exhausted."
    assert document["metadata"]["citation"] == "[INC-1: Root Cause]"
    assert document["metadata"]["keyword_score"] == 0.35
