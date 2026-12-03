"""LLM access: Groq-hosted gpt-oss models with retries, timeouts and a fallback model.

Resilience, in layers:
1. Timeout:  each call is cut off after LLM_TIMEOUT_SECONDS.
2. Retries:  temporary errors (rate limit, 5xx, connection) are retried LLM_MAX_RETRIES
             times on the same model, with backoff (built into the Groq client).
3. Fallback: if the main model (gpt-oss-120b) still fails, the same request goes to the
             fallback model (gpt-oss-20b). It has a separate rate limit on Groq, so it often
             still works when the main model is throttled.
4. Error:    if both fail, LLMServiceError is raised. The API turns it into a clear
             "temporarily unavailable" message instead of a crash.

Limit: both models are on Groq, so a full Groq outage is not covered. A second provider
can be added as another fallback without changing any caller.

Usage:
    llm = build_llm(settings)                                  # plain chat
    llm = build_llm(settings, tools=[search_tool])             # agent that can call tools
    llm = build_llm(settings, structured_output=RoutingPlan)   # returns a Pydantic object
    reply = await ainvoke_llm(llm, messages, config)
"""

from collections.abc import Sequence
from typing import Any

import groq
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_groq import ChatGroq
from pydantic import BaseModel

from app.core.config import Settings
from app.core.exceptions import LLMServiceError
from app.core.logging import get_logger

log = get_logger(__name__)

# Errors worth retrying on the fallback model. groq.APIError covers connection problems,
# timeouts, rate limits (429) and server errors (5xx), and also unknown-model errors (404).
FALLBACK_ON: tuple[type[BaseException], ...] = (groq.APIError, TimeoutError)


def create_chat_model(settings: Settings, model: str, *, streaming: bool = False) -> ChatGroq:
    if settings.llm_api_key is None:
        raise LLMServiceError("The language model is not configured (LLM_API_KEY is missing).")
    return ChatGroq(
        model=model,
        api_key=settings.llm_api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        reasoning_effort=settings.llm_reasoning_effort,
        streaming=streaming,
    )


def build_llm(
    settings: Settings,
    *,
    tools: Sequence[Any] | None = None,
    structured_output: type[BaseModel] | None = None,
    streaming: bool = False,
    primary_model: str | None = None,
) -> Runnable:
    """Main model with the fallback model behind it.

    Tools or structured output are attached to EACH model before combining them, so the
    fallback behaves exactly like the main model (same tools, same output format).
    primary_model overrides the main model, e.g. to demo a failure with a model that does not exist.
    """
    if tools and structured_output:
        raise ValueError("Use either tools or structured_output, not both")

    models = [
        create_chat_model(settings, primary_model or settings.llm_model, streaming=streaming),
        create_chat_model(settings, settings.llm_fallback_model, streaming=streaming),
    ]
    primary, fallback = (_attach(model, tools, structured_output) for model in models)
    return primary.with_fallbacks([fallback], exceptions_to_handle=FALLBACK_ON)


def _attach(model: ChatGroq, tools: Sequence[Any] | None, schema: type[BaseModel] | None) -> Runnable:
    if tools:
        return model.bind_tools(list(tools))
    if schema:
        return model.with_structured_output(schema)
    return model


async def ainvoke_llm(
    llm: Runnable,
    messages: Sequence[BaseMessage] | str,
    config: RunnableConfig | None = None,
) -> Any:
    """Call the LLM. If the main AND fallback models both fail, raise LLMServiceError."""
    try:
        return await llm.ainvoke(messages, config=config)
    except FALLBACK_ON as exc:
        log.error("llm_unavailable", error_type=type(exc).__name__, error=str(exc)[:300])
        raise LLMServiceError(details={"error_type": type(exc).__name__}) from exc


def model_used(reply: Any) -> str | None:
    """Which model actually answered (shows whether the fallback was used). None if unknown."""
    metadata = getattr(reply, "response_metadata", None) or {}
    return metadata.get("model_name")
