# Tools: MCP server and Python analysis

Documents say what **happened**. Some questions need what is true **now**, or an **exact
count**:

- *"Is card authorization working right now, and who is on call for card services?"*
- *"Have the corrective actions for INC-2026-033 been completed?"*
- *"How many incident reports per department were there in 2026?"*

The supervisor routes these (`tool_question`) to the **tool agent**.

```
supervisor ─tool_question─► tool_executor ─► response_agent ─► validator ─► memory_agent
                              │  LLM chooses tools (only those the role may use)
                              │  each tool checks the role again, in code
                              ├─► MCP server (mcp_server/server.py, stdio)
                              │     service_status · employee_directory · incident_record
                              └─► python_analysis (pandas over the documents the role may read)
```

## The tools

| Tool | What it returns | Roles | Code |
|---|---|---|---|
| `service_status` | Status of each system (operational, degraded, maintenance), 30-day uptime, last incident | all | MCP |
| `employee_directory` | Staff name, title, team, extension, on call now | analyst, admin | MCP |
| `incident_record` | Live incident ticket: status, severity, owner, progress of each corrective action | analyst, admin | MCP |
| `python_analysis` | Exact counts of documents, by department, type, month or quarter, with filters and an optional list | analyst, admin | local |

The MCP server's data is **dummy** (fictional people and figures), in
[enterprise_data.json](../mcp_server/data/enterprise_data.json), consistent with the documents
(e.g. INC-2026-014's three corrective actions with the same owners and due dates). In a real
bank these tools would call the monitoring system, the HR directory and the ticketing system.

## MCP

[Model Context Protocol](https://modelcontextprotocol.io) is the standard way to offer tools to
AI applications. [server.py](../mcp_server/server.py) uses the official Python SDK (`mcp` 2.x,
`MCPServer`). Any MCP client could list and call its tools.

- **Transport:** stdio. The API starts `python -m mcp_server.server` for each call
  ([mcp_client.py](../app/tools/mcp_client.py)), so nothing extra has to run. That costs
  about 3 seconds per call (Python starting). A production setup would run the server once and
  connect over HTTP; the same `Client` takes a URL.
- **Tests** connect to the same server object **in-process**, through the real MCP protocol
  ([test_tools.py](../tests/unit/test_tools.py)). One test also starts it as a separate process.
- **Security:** the server trusts its caller, so the role check happens on the API side,
  inside each tool (`authorize_tool_call`). The server is read-only, and must never be
  reachable by users directly.

## Python analysis, without running generated code

LLMs miscount. The analysis tool counts with pandas, so numbers are exact. The LLM does not
write code: it fills in fixed, validated options (`group_by`, document types, departments,
dates, `list_titles`), and fixed code does the work. Nothing model-written runs, so there is
nothing to sandbox. The data is the document catalog **filtered by role**: an analyst's counts
never include restricted documents.

## The tool agent

[tool_executor.py](../app/agents/nodes/tool_executor.py):

1. **Choose:** one LLM call with the tools bound. The prompt lists only the tools this role
   may use.
2. **Run:** chosen calls run at the same time. A call the role may not make is **refused in
   code**. Live example: a viewer's LLM asked `employee_directory` anyway, and it was refused.
3. **Look and repeat (ReAct):** the model sees the results and may call more tools for a missing
   part. The models used make one call per reply, so *"is it up **and** who is on call?"* takes
   two rounds. Limits: `TOOL_MAX_ROUNDS` 2, `TOOL_MAX_CALLS` 3, and the same call never runs
   twice.
4. **Answer:** results become sources (`[MCP-SERVICE-STATUS: Result]`, `[PYTHON-ANALYSIS: Result]`).
   They are screened for injected instructions like any document. The response agent answers
   from them with citations, and the validator checks citations and figures against them.

| Situation | Answer |
|---|---|
| Every call refused | Fixed message: "Your role doesn't have access to the tools needed…" |
| Some refused, some worked | Answer from the ones that worked; refused data never reaches the LLM |
| MCP server down / timeout | That tool is "failed"; if nothing worked, fixed "temporarily unavailable" message |
| LLM cannot choose tools | Fixed "temporarily unavailable" message |

## Live results (Groq)

| Question | Role | Tools | Result |
|---|---|---|---|
| Is card authorization working, and who is on call for card services? | analyst | `service_status`, then `employee_directory` (2 rounds) | Degraded; Dilini Wickramasinghe, ext. 4711 |
| Who is on call in payments operations? | viewer | `employee_directory`: **refused** | Fixed "no access" message |
| How many incident reports per department in 2026? | analyst | `python_analysis` | IT operations 6, payments 8, retail products 1 (exact; restricted reports not counted) |

One live answer wrote the date as 2024 instead of 2026. Validating tool answers against the
tool results (figures check) now flags that. The same run showed the model writing citation
IDs with Unicode non-breaking hyphens, which are now normalised.

## Try it

```powershell
python -m scripts.chat --role analyst "Is card authorization working right now, and who is on call for card services?"
python -m scripts.chat --role viewer  "Who is on call in payments operations?"
python -m scripts.chat --role analyst "How many incident reports per department were there in 2026?"
python -m mcp_server.server     # the MCP server on its own (stdio), for any MCP client
```
