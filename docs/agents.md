# Agent Design

## Graph (current)

```
START ─► supervisor ──knowledge_question──► retrieval_agent ──► response_agent ─► validator ─► memory_agent ─► END
           │  │                                                    ▲  ▲
           │  ├──research_question──► research_agent (RLM) ────────┤  │
           │  └──tool_question──────► tool_executor (MCP, analysis)┘  │
           └────────── conversational / out_of_scope / blocked ───────┘
```

Defined in `app/agents/graph.py`. Before the graph starts, the message is cleaned and
sensitive data masked; see the guardrails in [security.md](security.md). Later steps add the
human-approval node.

| Agent | Job | LLM? | File |
|---|---|---|---|
| **Supervisor** | Intent, task decomposition (1–3 search queries), filters, routing | Yes (structured output) | `nodes/supervisor.py` |
| **Retrieval agent** | Runs the searches through the `knowledge_search` tool, picks the evidence, retries without filters if needed | No | `nodes/retrieval.py` |
| **Research agent (RLM)** | For questions spanning many documents: explores a catalog, plans what to read, reads whole documents in recursive batches, condenses the notes. See [rlm.md](rlm.md) | Yes: planner (main model), readers (smaller model) | `nodes/research.py`, `app/rlm/` |
| **Response agent** | Writes the cited answer, or a fixed message when there is no evidence | Yes, only when there is evidence | `nodes/response.py` |
| **Tool agent** | For live data and exact counts: chooses MCP and analysis tools (ReAct loop, up to 2 rounds, 3 calls), each checking the role. See [tools.md](tools.md) | Yes: tool calling | `nodes/tool_executor.py`, `app/tools/` |
| **Validator** | Checks every LLM-written answer: prompt leak (blocked), citations, figures found in the sources, brand tone. Adds a note to the reader when something should be checked. See [security.md](security.md) | No (code checks) | `nodes/validator.py`, `app/security/guardrails.py` |
| **Memory agent** | Saves safe long-term memories, records the conversation, updates the running summary. See [memory.md](memory.md) | Only for the summary (smaller model) | `nodes/memory.py` |

## How state is shared

There are two channels (`app/agents/state.py`):

- **`AgentContext`: who is asking.** User ID, role and session, set once per request from
  the authenticated user. It is a frozen dataclass passed as LangGraph's *runtime context*,
  so nodes and tools can read it but nothing can change it during a run.
- **`AgentState`: what is happening.** Each node returns only the fields it owns:

  | Field | Written by |
  |---|---|
  | `plan` (`QueryPlan`) | supervisor |
  | `retrieved`, `retrieval` (`RetrievalReport`) | retrieval agent |
  | `retrieved`, `retrieval`, `research` (`ResearchReport`) | research agent |
  | `answer`, `citations`, `messages`, `answered_by` | response agent |
  | `validation` (`ValidationReport`); may replace `answer` and the stored message | validator |

  `messages` uses LangGraph's `add_messages` reducer, which **appends**. It keeps the
  conversation across turns. Every other field is reset at the start of each turn
  (`new_turn()`), so one question's results never leak into the next.

Typed models (Pydantic) are used for everything agents exchange, so a malformed plan fails
validation where it is produced instead of causing confusing errors two nodes later.

## Design decisions

**Routing is decided in code, not by the LLM.** The supervisor returns an *intent*.
`route_after_supervisor()` maps it to the next node, so a manipulated model output cannot send
the run to an arbitrary node.

**The role never comes from the LLM.** The `knowledge_search` tool takes query and filters
as arguments, but reads the role from `AgentContext`. Even if a prompt injection convinced
the model to ask for restricted documents, the search only covers namespaces the real user
may see. Without a user context the tool refuses (deny by default).

**IDs are extracted with a regular expression.** `INC-2026-014`, `POL-LEAVE-006` and similar
IDs in the question trigger an extra search restricted to that document or incident family.
The LLM cannot invent IDs.

**No evidence, no LLM.** If nothing relevant was found (all scores below
`RETRIEVAL_MIN_SCORE`) or search is down, the response agent returns a fixed message without
calling the LLM, so there is nothing to hallucinate from. Out-of-scope questions also get a
fixed, brand-safe message.

**Every part of a question gets evidence.** The supervisor splits multi-part questions into
several queries, and the retrieval agent takes sources round-robin across queries. Without
this, the "root cause" part of "root cause and corrective actions" took all the slots, and
the model wrongly said no corrective actions were documented. This was found in testing.

**Self-correcting retrieval.** If the supervisor's filters return nothing relevant (e.g. it
guessed the wrong department), the retrieval agent searches again without filters.

## Failure handling (no butterfly effect)

Each agent contains its own failures, so one problem does not cascade:

| Failure | Where it is caught | Effect |
|---|---|---|
| Supervisor LLM fails or returns an invalid plan | supervisor | Fallback plan: search with the question as typed |
| LLM chose invalid filters | `QueryPlan.search_filters()` | Filters dropped, search continues |
| One search query fails | retrieval agent | Answer from the other queries (marked partial) |
| One namespace fails | hybrid retriever | Results from the other namespaces (marked partial) |
| All search fails | retrieval agent | "Search unavailable" message, no LLM call |
| Response LLM fails (main and fallback) | response agent | "Temporarily unavailable" message |
| Research: planner fails / a reading call fails / time runs out | research agent | Title-word plan / answer from the documents read, naming the others / answer from what was read so far. See [rlm.md](rlm.md) |
| Prompt injection in the question / in a passage or document | supervisor / retrieval and research | Fixed refusal, no LLM call / that text is dropped |
| Answer leaks the prompt, or cites sources that were not read | validator | Replaced by a fixed message / note to the reader |
| Access-control or programming error | not caught | Stops the run: never turned into "no results" |

Each degradation is emitted as an activity event and visible in the trace.

## Observability

- **Activity events** (`app/observability/events.py`): `node_started`, `plan_ready`,
  `tool_call`, `retrieval_retry`, `retrieval_done`, `research_plan`, `research_split`,
  `research_batch`, `research_condense`, `research_done`, `response_done`, `memory_recalled`,
  `memory_done`, `input_checked`, `injection_check`, `passages_dropped`, `validation_done`,
  `degraded`. They are
  streamed on LangGraph's `custom` stream for the UI's activity panel.
- **LangSmith:** one trace per question (`chat_turn`), with nested runs for each agent, LLM
  call, tool call and retrieval, tagged with user, role and session.

## Known limits (addressed in later steps)

- Broad questions ("summarise all payment outages last year") used to get at most 8 sources
  from a few searches. The **research agent** now reads whole documents for these (6 of 6
  payment incidents instead of 3; see [rlm.md](rlm.md)).
- The validator checks citations and figures against the sources, not the meaning of each
  sentence. A claim reworded wrongly but cited correctly is not caught; an LLM judge could
  add this at one extra call per answer.

## Try it

```powershell
python -m scripts.chat --role analyst
python -m scripts.chat "What happened in INC-2026-014?" --role viewer
python -m scripts.chat "Summarise the payment outages in 2026" --role analyst   # research agent
```
