# Architecture

The assistant answers Northwind Commercial Bank employees' questions from internal documents
and live enterprise data. Every answer is cited, checked, limited to what the user's role may
see, and traced in LangSmith.

## System overview

![Architecture](architecture.svg)

(PNG version for slides: [architecture.png](architecture.png).) A simpler Mermaid version:

```mermaid
flowchart LR
    user([Employee]) --> ui[Streamlit UI<br/>chat + live activity panel]
    ui -- "HTTPS, Bearer token<br/>Server-Sent Events" --> api

    subgraph api[FastAPI backend]
        direction TB
        mw[Request ID + structured logs] --> auth[Login, JWT, role]
        auth --> rl[Token bucket<br/>rate limit]
        rl --> guard[Input guardrails<br/>normalise, mask PIN/card/NIC]
        guard --> graph[LangGraph agents]
    end

    graph -- "hybrid search<br/>(namespaces by access level)" --> pc[(Pinecone<br/>dense + BM25 sparse)]
    graph -- "gpt-oss-120b<br/>fallback gpt-oss-20b" --> groq[Groq LLMs]
    graph -- "stdio MCP" --> mcp[MCP server<br/>services, staff, incidents]
    graph --> docs[(Document library<br/>data/documents)]
    graph --> sqlite[(SQLite<br/>conversations + long-term memory)]
    api -. "traces: agents, tools,<br/>retrieval, LLM calls" .-> ls[LangSmith]
```

| Part | Technology | Code |
|---|---|---|
| UI | Streamlit; streams the answer and every agent event | [frontend/](../frontend/) |
| API | FastAPI, async, SSE (`/chat/stream`) | [app/api/](../app/api/) |
| Auth and roles | Hardcoded demo users, scrypt hashes, JWT, 3 roles | [app/auth/](../app/auth/) |
| Rate limiting | Token bucket per user, and per address for login | [app/core/rate_limit.py](../app/core/rate_limit.py) |
| Guardrails | Masking, injection scoring, passage screening, answer validator | [app/security/](../app/security/) |
| Agents | LangGraph `StateGraph`, 7 nodes | [app/agents/](../app/agents/) |
| Retrieval | Pinecone hybrid (dense `llama-text-embed-v2` + own BM25), one namespace per access level | [app/retrieval/](../app/retrieval/) |
| RLM | Plan, recursive reading in halving batches, recursive condensing | [app/rlm/](../app/rlm/) |
| Tools | MCP server (official SDK) and a pandas analysis tool | [mcp_server/](../mcp_server/), [app/tools/](../app/tools/) |
| Memory | LangGraph `AsyncSqliteSaver` (conversations) and `AsyncSqliteStore` (facts about the user) | [app/memory/](../app/memory/) |
| Observability | LangSmith, structlog, activity events | [app/observability/](../app/observability/) |

## The agent graph

```mermaid
flowchart TD
    start([question]) --> sup[Supervisor<br/>intent + search plan<br/>injection check first]
    sup -- "knowledge_question" --> ret[Retrieval agent<br/>hybrid search, retry once<br/>without filters]
    sup -- "research_question" --> res[Research agent - RLM<br/>plan, read in batches, condense]
    sup -- "tool_question" --> tool[Tool agent - ReAct<br/>MCP + Python analysis]
    sup -- "greeting / out of scope /<br/>blocked injection" --> resp
    ret --> resp[Response agent<br/>answer with citations, streamed]
    res --> resp
    tool --> resp
    resp --> val[Validator<br/>citations, figures, prompt leak, brand]
    val --> mem[Memory agent<br/>summary + long-term facts]
    mem --> done([final answer])
```

Each node does one job and writes its result into a shared, typed state
([state.py](../app/agents/state.py)). Details per agent: [agents.md](agents.md).

| Node | Job | LLM |
|---|---|---|
| Supervisor | Routes the question, rewrites follow-ups, picks search queries and filters | 120b (structured output) |
| Retrieval agent | Calls `knowledge_search` once per query; if nothing relevant, retries once without filters | none |
| Research agent | RLM over whole documents (see [rlm.md](rlm.md)) | 120b plans, 20b reads |
| Tool agent | Chooses and runs tools, up to 2 rounds and 3 calls (see [tools.md](tools.md)) | 120b (tool calling) |
| Response agent | Writes the answer from the sources only, with `[DOC-ID: Section]` citations | 120b, streamed |
| Validator | Blocks prompt leaks; flags unknown citations, figures not in the sources, off-brand tone | none (code) |
| Memory agent | Saves the facts the supervisor proposed, if code rules allow them; folds older messages into a summary | 20b (summary only) |

## One request, end to end

```mermaid
sequenceDiagram
    autonumber
    participant U as Streamlit UI
    participant A as FastAPI
    participant G as LangGraph
    participant P as Pinecone
    participant L as Groq
    participant S as LangSmith
    U->>A: POST /chat/stream {message, session_id}
    A->>A: JWT -> role, token bucket, mask input
    A->>G: run turn (user, role, session)
    G->>L: supervisor plan
    G-->>U: activity: plan_ready
    G->>P: hybrid search (only the role's namespaces)
    G-->>U: activity: tool_call, retrieval_done (scores)
    G->>L: answer from sources
    G-->>U: token, token, ...
    G->>G: validator, memory
    G-->>U: final (answer, citations, sources), done
    G-)S: whole run traced (nodes, tools, LLM calls)
```

## Security is in layers

Access is enforced where the data is read, not only in the prompt:

1. **API:** a valid JWT is needed; the role comes from the token, never from the message.
2. **Retrieval:** Pinecone is queried only in the namespaces the role may read
   (viewer: internal; analyst: + confidential; administrator: + restricted).
3. **Research and analysis:** the document catalog is filtered by role before the LLM sees it;
   an ID the role may not read is dropped from the plan in code.
4. **Tools:** each tool checks the role itself (`authorize_tool_call`), whatever the LLM asked.
5. **Output:** the validator checks the answer against the sources it was given.

See [security.md](security.md).

## Design choices

- **Supervisor + specialists, not one big agent.** Each path has a cost and failure profile:
  a normal question is 2 LLM calls; research or tools only run when needed.
- **Fixed answers where possible.** Greetings, refusals, blocked injections and outages get
  fixed messages without an LLM call: cheaper, faster and predictable.
- **Graceful degradation.** Every dependency failure has a defined smaller answer, see
  [error_handling.md](error_handling.md).
- **Transparency.** Every node emits activity events that the UI shows live, and LangSmith
  keeps the full trace: see [observability.md](observability.md).

More: [model_selection.md](model_selection.md) · [retrieval.md](retrieval.md) ·
[memory.md](memory.md) · [assumptions_and_tradeoffs.md](assumptions_and_tradeoffs.md)
