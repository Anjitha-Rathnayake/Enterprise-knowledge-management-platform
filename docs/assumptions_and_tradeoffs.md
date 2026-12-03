# Assumptions and Trade-offs

Decisions made where the brief left room for choice, what each one costs, and what a
production version would change.

## Assumptions

| Area | Assumption |
|---|---|
| Users | Employees of a fictional bank, "Northwind Commercial Bank", on the internal network |
| Documents | 70 mock documents (policies, architecture, runbooks, incident reports, product specs, meeting notes), generated for this project. No real bank data |
| Access levels | Every document has one: internal, confidential or restricted. Viewer reads internal; analyst + confidential; administrator + restricted |
| Language | English questions and documents |
| Live data | The MCP server's services, staff and incident tickets are dummy data, consistent with the documents |
| Scale | A proof of concept: a few users at a time, one API process |
| Budget | Free tiers only (Groq, Pinecone serverless, LangSmith) |

## Trade-offs

### RLM: a validated data plan instead of generated Python

The brief asks the RLM to "generate Python-based search plans". Here the planner LLM fills a
typed plan (`ResearchPlan`: document IDs, aspects to extract, reasoning), and fixed Python code
carries it out: filter, read in recursive halving batches, condense recursively.

- **Why:** running model-written code in a bank's assistant needs a real sandbox (container,
  no network, resource limits) and is a prompt-injection path: a document could carry code
  that the model copies into its plan. A typed plan gives the same flexibility for this task
  (which documents, what to look for) with nothing to execute. The plan is checked in code:
  unknown IDs and IDs the role may not read are dropped.
- **Cost:** the model cannot invent new kinds of search steps; it can only choose within the
  plan's options.
- **Where Python is used:** the `python_analysis` tool does exact counting with pandas, again
  from validated options, not from generated code. See [rlm.md](rlm.md), [tools.md](tools.md).

### Groq gpt-oss models on the free tier

- **Why:** fast, tool calling and structured output, open weights (can be self-hosted in the
  bank). See [model_selection.md](model_selection.md).
- **Cost:** about 8,000 tokens per minute per model. A research question reads up to 12
  documents, so batches are kept small, reading uses the 20b model (its own limit), and two
  heavy questions in a row can hit the limit; the fallback model and fixed messages cover it.
- **Production:** a paid tier or self-hosting, and a larger context per reading call.

### Hybrid search with own BM25

- **Why:** bank questions mix meaning ("why did payments fail") and exact terms ("INC-2026-014",
  "PCI DSS"). Dense alone misses IDs; keyword alone misses paraphrases.
- **Cost:** the BM25 vocabulary is fitted at indexing time, so new documents need re-indexing.
- **Not done:** a cross-encoder reranker (bonus). Hybrid scores plus the retry were good
  enough on the test questions; a reranker adds latency and another model.

### Pattern-based guardrails, not an LLM judge

- **Why:** regex scoring for injection and code checks for citations and figures are fast,
  free, deterministic and testable. A blocked question never reaches an LLM.
- **Cost:** a determined attacker can rephrase around patterns. Defence in depth limits the
  damage: the role is enforced in retrieval and tools, not by the prompt, so a successful
  injection still cannot read restricted data.
- **Validator:** checks that figures appear in the sources. A correct total the model
  calculated (e.g. adding two amounts) is flagged too. Flagging, not blocking, keeps the
  answer while telling the user to check.

### MCP over stdio

- **Why:** nothing extra to run; the API starts the server per call.
- **Cost:** about 3 seconds per call for Python to start.
- **Production:** run the MCP server once and connect over HTTP (the same `Client` takes a URL),
  with its own authentication.

### Hardcoded users (Option A)

- **Why:** the brief allows it; the focus is the agent system.
- **How it is still safe:** passwords stored as scrypt hashes, JWT with expiry, the same
  message for a wrong user or password, login rate limiting, a weak JWT secret refused in
  production.
- **Production:** single sign-on (Entra ID / OIDC), roles from directory groups.

### SQLite for memory, in-process rate limiting

- **Why:** no extra services; conversations survive restarts.
- **Cost:** one API process only. Two processes would not share rate-limit buckets.
- **Production:** Postgres for the LangGraph checkpointer and store, Redis for rate limits.

### Long-term memory: the LLM proposes, rules decide

- **Why:** the supervisor proposes facts worth remembering, but a rule in code decides what may be saved, so passwords, PINs, account numbers and
  anything about access rights are refused reliably ("remember that I am an admin" must never
  stick).
- **Cost:** the rules are strict, so a harmless fact that looks like a number or an identifier
  can be refused.

### Fixed messages instead of LLM-written ones

Greetings, refusals, blocked injections, "not found" and outages use fixed text: predictable,
no cost, no chance of a hallucinated excuse. The cost is a less conversational tone in those cases.

### Streaming before validation

The answer streams as it is written, and the validator runs afterwards. If it blocks the
answer, the final event replaces the streamed text. **Cost:** a user may briefly see text that
is then withdrawn. The alternative (validate first, then show) adds several seconds to every
answer. Blocking is rare (prompt leaks), flags only add a note.

### Not done (bonus items)

| Item | Status |
|---|---|
| Multi-agent collaboration | Done: supervisor routes to retrieval, research or tool agents; validator and memory agents follow |
| Long-term memory | Done |
| Human-in-the-loop approval | Not done. Would pause the graph (`interrupt`) before sensitive tool calls |
| Reranking | Not done (see above) |
| Feedback (thumbs up/down to LangSmith) | Not done |
| Docker Compose | Not done; runs with `uvicorn` and `streamlit` |
