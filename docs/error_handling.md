# Error Handling

The rule: **when something fails, give the best smaller answer that is still true, and say
so.** The assistant never invents an answer to cover for a failure, and never shows a stack
trace or provider error to the user.

## How errors are shaped

All expected errors are subclasses of `AppError` ([exceptions.py](../app/core/exceptions.py)).
Each has a fixed HTTP status and a stable code, so the UI reacts to the code, not to the text.

```json
{"error": {"code": "LLM_UNAVAILABLE", "message": "The language model is temporarily unavailable...", "request_id": "3f2c..."}}
```

- The `request_id` is also in the `X-Request-ID` header, in every log line and in the
  LangSmith trace metadata, so a user's report can be matched to the exact logs and trace.
- The message is written for users. Internal details (provider error text, failed namespaces)
  go to the logs only.
- Once a streamed answer has started, HTTP status codes can no longer change. Failures after
  that are sent as an `error` event, then `done`. The UI shows the message in the chat.

| Code | HTTP | When |
|---|---|---|
| `VALIDATION_ERROR` | 422 | Missing or invalid fields. Field names are listed, values are not echoed |
| `INVALID_REQUEST` | 400 | Valid shape, invalid content (e.g. reversed date filter) |
| `NOT_AUTHENTICATED` | 401 | No token, a bad or expired token, or a wrong password |
| `NOT_AUTHORIZED` | 403 | The role may not do this (admin endpoints, a tool) |
| `NOT_FOUND` | 404 | Unknown URL, or another user's conversation |
| `RATE_LIMITED` | 429 | Token bucket empty. `Retry-After` header says how long to wait |
| `LLM_UNAVAILABLE`, `SEARCH_UNAVAILABLE`, `MCP_UNAVAILABLE`, `ASSISTANT_UNAVAILABLE` | 503 | A dependency failed |
| `CHAT_TIMEOUT`, `TOOL_TIMEOUT` | 504 | Too slow |
| `INTERNAL_ERROR` | 500 | A bug. Full stack trace logged, a generic message returned |

## Each failure and what the user gets

### LLM failures (Groq)

| Failure | What happens |
|---|---|
| Main model slow, rate limited (429), 5xx, connection lost | 1 retry, then the same request goes to `gpt-oss-20b` (its own rate limit on Groq). The activity panel shows which model answered |
| Both models fail | `LLMServiceError`. Each agent then degrades in its own way (below) |
| Supervisor cannot plan | Plain search with the question itself (`planned_by: fallback`) |
| Research planner fails | A plan from title-word matching |
| A research reading batch fails | Those documents are marked failed, the others continue; the answer says what was not read |
| Tool agent cannot choose tools | Fixed "temporarily unavailable" message |
| Response agent fails | Fixed `LLM_UNAVAILABLE_MESSAGE`, no guessed answer |
| Memory summary fails | Logged; the answer is still delivered |

Code: [llm/client.py](../app/llm/client.py) (`with_fallbacks`, timeouts, retries).
Try it: `python -m scripts.llm_check --break-primary`.

### Vector database failures (Pinecone)

Searches run in one namespace per access level, in parallel.

| Failure | What happens |
|---|---|
| One namespace fails | Results from the others, marked **partial**; the UI shows a warning |
| Every namespace fails, or embedding fails | `VectorStoreError`; the retrieval agent reports `search_unavailable` and the user gets the fixed "search is temporarily unavailable" message |
| Pinecone slower than `RETRIEVAL_TIMEOUT_SECONDS` (15 s) | Treated as a failure, same as above |
| No relevant results with filters | One retry without the filters, then an honest "not found" |

Code: [hybrid.py](../app/retrieval/hybrid.py), [retrieval.py](../app/agents/nodes/retrieval.py).

### MCP server and tool failures

| Failure | What happens |
|---|---|
| MCP server cannot start or does not answer in `MCP_TIMEOUT_SECONDS` (20 s) | `MCPServiceError`; that tool call is "failed" |
| Some tools fail, some work | Answer from the ones that worked, marked partial |
| Every tool call fails | Fixed `TOOLS_UNAVAILABLE_MESSAGE` |
| The role may not use the tool | "denied"; the data never reaches the LLM. All denied: fixed `TOOLS_DENIED_MESSAGE` |
| Invalid tool arguments from the LLM | Pydantic rejects them; the call is "failed" |
| Tool result contains instructions | Dropped like an injected document |

Code: [mcp_client.py](../app/tools/mcp_client.py), [tool_executor.py](../app/agents/nodes/tool_executor.py).

### Timeouts

Each layer has its own limit, and the inner limits leave time for the outer ones:

| Limit | Default | On timeout |
|---|---|---|
| One LLM call | 30 s, 1 retry | fallback model |
| One search | 15 s | search unavailable / partial |
| One MCP call | 20 s | tool "failed" |
| Research reading | 60 s | partial notes from what was read |
| Whole chat turn | 120 s | `CHAT_TIMEOUT` (504, or an `error` event when streaming) |

### Invalid requests

- **Bad input:** Pydantic models on every endpoint, so 422 with the field names. The message
  is limited to 2,000 characters.
- **Auth:** missing, malformed or expired token gives 401; a wrong user or password gives
  the same message for both (no hint which was wrong).
- **Abuse:** the token bucket gives 429 **before** streaming starts; login is limited per
  address.
- **Prompt injection:** refused with a fixed message, without calling any LLM (see
  [security.md](security.md)).

### Startup and readiness

- Missing API keys are reported at startup. `GET /health/ready` shows each dependency's
  state (`degraded` instead of crashing).
- The UI turns a lost API connection into "Cannot reach the assistant service. Is the API
  running?" and a 401 into a return to sign-in.

## Proved by tests

| Case | Test |
|---|---|
| Fallback model answers when the main model fails | `test_fallback_model_answers_when_main_model_fails` ([test_llm_and_tracing.py](../tests/unit/test_llm_and_tracing.py)) |
| Both models fail raises `LLMServiceError` | `test_both_models_failing_raises_llm_service_error` |
| Supervisor failure falls back to plain search | `test_supervisor_failure_falls_back_to_plain_search` ([test_agent_graph.py](../tests/unit/test_agent_graph.py)) |
| One namespace fails: partial results | `test_one_failed_namespace_returns_partial_results` ([test_hybrid_retrieval.py](../tests/unit/test_hybrid_retrieval.py)) |
| Every namespace fails: error | `test_all_namespaces_failing_raises` |
| MCP server down: fixed message | `test_mcp_server_down_gives_a_fixed_message` ([test_tools.py](../tests/unit/test_tools.py)) |
| MCP server unreachable: service error | `test_an_unreachable_server_raises_a_service_error` |
| Research batch fails, others continue | `test_a_failed_batch_is_recorded_and_the_others_continue` ([test_research.py](../tests/unit/test_research.py)) |
| Every research batch fails: fixed message | `test_research_with_every_reading_call_failing_gives_a_fixed_message` |
| Memory failure does not stop the answer | `test_memory_failure_does_not_stop_the_answer` ([test_memory.py](../tests/unit/test_memory.py)) |
| Failure during a stream becomes an `error` event | `test_failure_during_stream_becomes_error_event` ([test_chat_api.py](../tests/unit/test_chat_api.py)) |
| Invalid requests rejected | `test_invalid_requests_are_rejected` |
| 429 before streaming starts | `test_rate_limited_stream_gets_429_before_streaming` |
| Unexpected error: generic 500, nothing leaked | `test_unexpected_error_returns_generic_500_without_leaking` ([test_errors_and_middleware.py](../tests/unit/test_errors_and_middleware.py)) |
| 422 lists fields without echoing values | `test_validation_error_lists_fields_without_echoing_values` |
| Readiness degraded when keys are missing | `test_readiness_is_degraded_when_keys_are_missing` ([test_health.py](../tests/unit/test_health.py)) |
| UI: lost connection becomes an error | `test_lost_connection_becomes_an_error_event` ([test_frontend.py](../tests/unit/test_frontend.py)) |
