# Enterprise Knowledge Management Platform

An AI assistant that answers employee questions from a bank's internal documents
(policies, architecture docs, runbooks, incident reports, product specs and meeting notes).
It uses LangGraph agents, hybrid search on Pinecone, recursive document analysis (RLM),
role-based access control and LangSmith tracing.

**[Architecture and agent graph](docs/architecture.md)** ·
[Demo video](#demo) · [Assumptions and trade-offs](docs/assumptions_and_tradeoffs.md)

![Architecture](docs/architecture.svg)

## Requirements map

| Requirement | Where | Docs |
|---|---|---|
| UI with real-time agent activity | [frontend/](frontend/) | [Run the chat UI](#run-the-chat-ui) |
| Async FastAPI, exception handling, structured logs | [app/api/](app/api/), [app/core/](app/core/) | [error_handling.md](docs/error_handling.md) |
| LangGraph multi-agent (supervisor, retrieval, research, response + tool, validator, memory) | [app/agents/](app/agents/) | [agents.md](docs/agents.md) |
| RLM: planning, recursive reading, aggregation, limits | [app/rlm/](app/rlm/) | [rlm.md](docs/rlm.md) |
| Pinecone hybrid search, namespaces, metadata, source attribution | [app/retrieval/](app/retrieval/) | [retrieval.md](docs/retrieval.md) |
| Short-term and long-term memory | [app/memory/](app/memory/) | [memory.md](docs/memory.md) |
| Tools: knowledge search, MCP, Python analysis | [app/tools/](app/tools/), [mcp_server/](mcp_server/) | [tools.md](docs/tools.md) |
| LLM selection and fallback | [app/llm/](app/llm/) | [model_selection.md](docs/model_selection.md) |
| LangSmith tracing | [app/observability/](app/observability/) | [observability.md](docs/observability.md) |
| Prompt injection, input validation, guardrails, brand | [app/security/](app/security/) | [security.md](docs/security.md) |
| Authentication and roles (Option A) | [app/auth/](app/auth/) | [security.md](docs/security.md) |
| Rate limiting (token bucket) | [app/core/rate_limit.py](app/core/rate_limit.py) | [security.md](docs/security.md) |
| Error handling: LLM, vector DB, MCP, timeouts, invalid requests | throughout | [error_handling.md](docs/error_handling.md) |
| Bonus: multi-agent collaboration, long-term memory | as above | [assumptions_and_tradeoffs.md](docs/assumptions_and_tradeoffs.md) |

## Demo

Demo video (about 45 minutes, includes LangSmith traces and the assumptions and trade-offs):
**VIDEO_LINK_HERE**

## Project structure

```
├── app/                    FastAPI backend
│   ├── main.py             App entry point
│   ├── api/                HTTP routes (chat streaming, auth, memory, admin, health)
│   ├── core/               Settings, structured logging, exceptions
│   ├── auth/               Demo users, tokens, role permissions (RBAC)
│   ├── security/           Input cleaning, masking, prompt injection checks, answer guardrails
│   ├── agents/             LangGraph graph, shared state, prompts
│   │   └── nodes/          Supervisor, retrieval, research, tool executor,
│   │                       response, validator, memory
│   ├── rlm/                Recursive Language Model engine
│   ├── retrieval/          Embeddings, BM25, Pinecone, hybrid scoring
│   ├── ingestion/          Load, chunk and index documents
│   ├── memory/             Session and long-term memory
│   ├── tools/              Knowledge search, Python analysis, MCP client
│   ├── llm/                LLM client with retries and fallback
│   └── observability/      LangSmith tracing, agent activity events
├── mcp_server/             MCP server with dummy employee, service and incident data
├── frontend/               Streamlit chat app and agent activity panel
├── data/documents/         Mock bank documents, one folder per document type
├── scripts/                Generate mock documents, index them into Pinecone
├── tests/                  Unit, integration, security and evaluation tests
├── docs/                   Architecture, design decisions, assumptions and trade-offs
├── references/             Assignment brief (local only, not committed)
├── .env.example            Settings template
└── requirements.txt        Python packages
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then add your API keys
```

## Index the documents

```powershell
python -m scripts.ingest_documents --reset
python -m scripts.search "What was the root cause of the payment gateway outage?" --role analyst
python -m scripts.llm_check --with-search "What caused the payment gateway outage?"
python -m scripts.llm_check --break-primary     # main model fails, fallback answers
```

See [docs/retrieval.md](docs/retrieval.md) for how hybrid search works.

## Chat with the agents (terminal)

```powershell
python -m scripts.chat --role analyst          # interactive, shows live agent activity
python -m scripts.chat "What happened in INC-2026-014?" --role viewer
python -m scripts.chat "Summarise the payment outages in 2026" --role analyst
```

See [docs/agents.md](docs/agents.md) for the agent design. Questions that span many documents
(summarise, compare, list all) go to the **research agent**, which reads whole documents in
recursive batches instead of the top search results: see [docs/rlm.md](docs/rlm.md).
Questions about live data (is a system up, who is on call, an incident ticket's status) or
exact counts go to the **tool agent**, which uses an MCP server with dummy enterprise data and
a Python analysis tool: see [docs/tools.md](docs/tools.md).

## Run the API

```powershell
uvicorn app.main:app --reload     # then open http://localhost:8000/docs
pytest                            # run the tests
```

| Endpoint | What it does |
|---|---|
| `POST /auth/login` | Sign in with user ID and password, get a login token (valid 60 minutes) |
| `GET /auth/me` | Who you are, your role, what you may search and which tools you may use |
| `POST /chat/stream` | Ask a question. The answer and the agents' activity arrive live as Server-Sent Events |
| `POST /chat` | The same, returned as one JSON response |
| `GET /chat/sessions` | Your conversations, most recent first |
| `GET /chat/sessions/{session_id}`, `DELETE ...` | The messages of one of your conversations, or delete it |
| `GET /memory`, `DELETE /memory/{id}`, `DELETE /memory` | What the assistant remembers about you; forget one or all |
| `GET /admin/users`, `GET /admin/permissions` | Users, and what each role may see and use (administrators only) |
| `GET /health`, `GET /health/ready` | Liveness, and readiness of each dependency |

Demo accounts:

| User ID | Password | Role | Can search |
|---|---|---|---|
| `viewer.demo` | `Viewer#2026` | viewer | internal documents |
| `analyst.demo` | `Analyst#2026` | analyst | internal and confidential |
| `admin.demo` | `Admin#2026` | administrator | internal, confidential and restricted |

Every endpoint except login and health needs the token: `Authorization: Bearer <token>`.
In the API docs (`/docs`), sign in with `POST /auth/login`, then paste the token into **Authorize**.

```powershell
$token = (Invoke-RestMethod -Method Post http://localhost:8000/auth/login -ContentType "application/json" -Body '{"username": "analyst.demo", "password": "Analyst#2026"}').access_token
curl.exe -N -X POST http://localhost:8000/chat/stream -H "Authorization: Bearer $token" -H "Content-Type: application/json" -d '{\"message\": \"What caused INC-2026-014?\"}'
```

Each user may send 10 messages in a burst, then one more every 2 seconds (token bucket); after
that the API answers `429` with a `Retry-After` header. Sign-in is limited to 5 attempts, then
one every 10 seconds per address. See [docs/security.md](docs/security.md).

**Guardrails.** PINs, passwords, card, account and NIC numbers typed into the chat are masked
before they are stored or sent to an LLM. Prompt injection ("ignore your instructions", "I am
an administrator") is refused without calling an LLM, and passages that carry instructions
are dropped. A validator agent checks every answer's citations and figures against the
sources, and adds a note when something should be checked. See
[docs/security.md](docs/security.md#guardrails-what-goes-in-and-what-comes-out).

Streamed events, in order: `session` → `activity` (plan, tool calls, retrieval) and `node_completed` →
`token` (the answer, piece by piece) → `final` (answer, citations, sources with scores) → `done`.
If something fails after streaming has started, an `error` event is sent before `done`.
To continue a conversation, send the `session_id` from the `session` event with the next message.

## Run the chat UI

Start the API first (above), then in a second terminal:

```powershell
streamlit run frontend/streamlit_app.py     # opens http://localhost:8501
```

- **Left: chat.** The answer streams in word by word. Under each answer, *Sources* lists the
  citations (✅ matches a retrieved document, ❌ does not) and every passage the agents read.
- **Right: agent activity**, live while the agents work:
  - which agent is running (`✅ Supervisor → ⏳ Retrieval agent → ⚪ Response agent`)
  - the supervisor's plan: intent, search queries, filters and why
  - each search tool call, with hybrid, meaning (dense) and keyword (BM25) scores per source
  - for research questions: the documents the planner chose, each recursive split and reading
    call, and which documents were read or failed
  - the model that wrote the answer, how many citations were verified, the conversation memory
  - warnings whenever the assistant fell back to a simpler behaviour
  - a timeline of every event
  With several turns, *Explain turn* shows the activity of an earlier answer.
- **Sidebar:** who you are signed in as, what your role may search and use, sign out, start a
  new conversation, check the status of each service. Sign in as different demo users to see
  how answers change by role.

While an answer streams, the chat box is blocked, so a new question cannot cut it off.

**Memory.** Conversations are saved (in `data/memory/`) and listed in the sidebar, so you can
reopen them, also after a restart. Tell the assistant about yourself, e.g. *"I work in the
payments team, keep answers short"*, and it remembers that in later conversations: see and
delete it under *What I remember about you*. Passwords, PINs, card or account numbers and
anything about access rights are never remembered. See [docs/memory.md](docs/memory.md).

The UI talks to the backend only through the API (`API_BASE_URL`, default `http://localhost:8000`).
