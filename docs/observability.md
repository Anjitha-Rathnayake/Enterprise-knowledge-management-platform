# Observability

Three views of the same work, for three audiences:

| View | For | Where |
|---|---|---|
| **Activity panel** | The user: what the agents are doing right now, and why | Streamlit, right side |
| **LangSmith traces** | Developers: every node, LLM call, tool call and search, with inputs, outputs, tokens and timing | smith.langchain.com, project `enterprise-knowledge-assistant` |
| **Structured logs** | Operations: errors, timings, security events | stdout, console or JSON |

All three share the same IDs: `request_id` (also the `X-Request-ID` response header) and
`session_id`. A user's error message can be followed to the log lines and the trace.

## LangSmith

Turn it on in `.env`:

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=enterprise-knowledge-assistant
```

Each question is **one trace** named `chat_turn` ([runner.py](../app/agents/runner.py)). Inside it:

| What | How it appears |
|---|---|
| Agent transitions | One child run per LangGraph node: `supervisor` → `retrieval_agent` / `research_agent` / `tool_executor` → `response_agent` → `validator` → `memory_agent` |
| LLM calls | `ChatGroq` runs with prompt, answer, tokens, latency, and which model answered (a fallback shows as a second model run) |
| Retrieval | `hybrid_search` (run type *retriever*, [hybrid.py](../app/retrieval/hybrid.py)) with the query, role, filters and every returned passage with its dense, BM25 and hybrid scores |
| Tool calls | `knowledge_search`, `service_status`, `employee_directory`, `incident_record`, `python_analysis` with arguments and results |
| RLM | The planner call, every reading batch (one 20b call per batch) and every condensing call |

**Metadata on every trace** ([tracing.py](../app/observability/tracing.py)): `user_id`, `role`,
`session_id`, `request_id`, and tags `api` or `cli` plus `role:analyst` etc. Useful filters:

- `metadata.session_id = "..."`: LangSmith's **Threads** view shows a whole conversation.
- tag `role:viewer`: check that viewers never received confidential sources.
- error status: failed runs, with the exception on the exact node.

What is **not** sent to LangSmith: the user's raw input when it contained a PIN, password, card
or NIC number. Masking happens before the graph starts, so traces only see placeholders such as `PIN is [SECRET]` or `[CARD ••••1234]`.

## Activity events (live in the UI)

Nodes call `emit_event(type, node, ...)` ([events.py](../app/observability/events.py)).
LangGraph delivers them on its *custom* stream; the API forwards them as SSE `activity` events.

| Event | Node | Shows |
|---|---|---|
| `input_checked` | guardrails | What was masked in the question |
| `injection_check`, `plan_ready` | supervisor | Injection verdict; intent, search queries, filters, reasoning |
| `tool_call`, `retrieval_retry`, `retrieval_done`, `passages_dropped` | retrieval agent | Each search, scores per source, partial or failed |
| `research_plan`, `research_split`, `research_batch`, `research_condense`, `research_done` | research agent | Chosen documents, each recursive split and reading call, coverage |
| `tool_call`, `tool_result` | tool agent | Tool, arguments, round, ok / denied / failed |
| `response_done` | response agent | Model used, unverified citations |
| `validation_done` | validator | passed / flagged / blocked, with each issue |
| `memory_recalled`, `memory_done` | memory agent | Facts used, saved or refused |
| `degraded` | any | A fallback was used, and why |

The panel also shows which node is running (from LangGraph's *updates* stream) and a full
timeline. *Explain turn* shows the activity of any earlier answer.
Terminal version: `python -m scripts.chat` prints the same events as grey lines.

## Structured logs

[logging.py](../app/core/logging.py) uses structlog: an event name plus key-value fields.

```
2026-12-04T09:12:03Z [info] request_completed  request_id=3f2c.. method=POST path=/chat/stream status_code=200 duration_ms=4120.5
2026-12-04T09:12:01Z [warning] namespace_search_failed  request_id=3f2c.. namespace=confidential error=...
2026-12-04T09:12:00Z [warning] prompt_injection_blocked  request_id=9a1b.. user_id=analyst.demo role=analyst patterns=['override_instructions', 'reveal_system_prompt']
```

- `LOG_FORMAT=json` for log tools, `console` for development.
- `request_id` is bound once per request and added to every line, also from agents and tools.
- Client errors are warnings, dependency failures are errors, bugs are logged with the full
  stack trace (see [error_handling.md](error_handling.md)).
- Never logged: passwords, tokens, API keys, raw question text with sensitive data.

## Health

- `GET /health`: the process is alive.
- `GET /health/ready`: LLM key, Pinecone key, LangSmith key, agents built, memory on disk:
  each true or false, overall `ready` or `degraded`. The UI sidebar shows it.
