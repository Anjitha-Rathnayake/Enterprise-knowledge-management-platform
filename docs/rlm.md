# Research agent: Recursive Language Model (RLM)

How questions that span many documents are answered: *"Summarise the payment outages in
2026"*, *"compare our leave and travel policies"*, *"what did our incidents have in common?"*.

## The problem

Normal retrieval finds the 8 best passages, at most 3 per document. That is right for *"what
caused INC-2026-014?"*, but not for a summary of a whole year. The answer is spread over many
documents, and the top 8 passages cover only some of them.

Measured before this step, as an analyst: *"summarise payment outages last year"* covered only
3 of the 6 payment incidents. It also gave a wrong time, because it was pieced together from
fragments of different reports.

## The idea

Zhang & Khattab's *Recursive Language Models* (2025): do not paste a huge context into one
prompt. Treat the documents as an **environment** the model explores. Look at what is there
first, then read it in pieces through **recursive sub-calls**, and combine the results.

```
                        ┌──────────── research_agent (app/agents/nodes/research.py) ────────────┐
question ─► supervisor ─┤ 1 explore   catalog: ID, date, type, department, title. No text.     │
 intent =               │             Only documents the role may read.        rlm/explorer.py  │
 research_question      │ 2 plan      LLM picks documents + what to extract    rlm/planner.py   │
                        │ 3 read      whole documents, in batches;              rlm/recursive_   │
                        │             too large? split in half, recurse         agent.py         │
                        │ 4 combine   notes merged; too long? condense, recurse rlm/aggregator.py│
                        └────────────────────────────────────┬───────────────────────────────────┘
                                                             ▼
                                   response_agent: answer from the cited notes + coverage line
```

### 1. Explore: a catalog, not the text

The planner sees one line per document: `INC-2026-014-RCA | 2026-09-15 | incident_report |
payments | Payment Gateway Outage - Root Cause Analysis`. That is about 30 tokens per document,
instead of hundreds for its text.

The supervisor's document types and dates narrow the catalog (e.g. "outages in 2026" means
incident reports dated 2026). Its **department filter is not applied**: a "payment outage" may
be filed under IT operations, so the planner judges that from the titles. A filter that would
leave nothing is ignored.

### 2. Plan: one call, checked in code

One call to the main model (`gpt-oss-120b`, structured output) returns a `ResearchPlan`:

- **`documents`:** the IDs to read, most relevant first.
- **`aspects`:** the points to extract from every document (e.g. *date and duration, root
  cause, customer impact, fix*), so notes from different documents line up.
- **`reasoning`:** one sentence on what was chosen and why.

Code then checks the plan. IDs not in the user's catalog are dropped, whether invented or above
the user's role, and the list is capped at `RESEARCH_MAX_DOCUMENTS` (12). If the planner fails
or picks nothing usable, a **fallback plan** reads the documents whose titles share the most
words with the question.

### 3. Read: recursive sub-calls

```
read(batch, depth):
    if the batch is over RESEARCH_BATCH_CHARS (6,000) and depth < RESEARCH_MAX_DEPTH:
        read(first half, depth + 1)  and  read(second half, depth + 1)    # at the same time
    else:
        one call to the small model (gpt-oss-20b) → cited notes
```

Documents are read **whole**, not as top-ranked fragments. Code writes each section under its
exact citation label (`[INC-2026-014-RCA: Root Cause]`), and the reader copies the labels. The
first version let the model compose citations itself, and it sometimes wrote the placeholder
`[DOC-ID: Overview]`.

Reading uses the **smaller model**: taking notes from given text is easy. It also has its own
rate limit on Groq, which leaves the main model's limit for planning and the answer.

Halving, rather than one call per document, keeps calls few. Related documents (the summary
and RCA of one incident) sit next to each other in the plan, so they usually stay in the same
half.

### 4. Combine: condense only if needed

1. Lines saying *"X: not relevant"* are dropped in code.
2. If the notes fit `RESEARCH_NOTES_CHARS` (6,000), they are used as they are, with no extra call.
3. If not, they are split in half, each half is shortened by one call, and the process repeats
   up to the depth limit. Citations stay attached to their facts.

Every citation in the notes is then compared with the sections actually read. Any that matches
none is reported (`unmatched_citations`, plus a warning in the activity panel), and the
answer's citation check marks it ❌.

### 5. Answer

The response agent writes from the notes with a research prompt:

- Every bullet and table row cites its facts.
- Dates and times are written exactly as in the notes, oldest first.
- The answer ends with a **coverage line**, e.g. *"Based on 8 documents available to you"*. If
  some documents could not be read, it names them and never claims the list is complete.

All sections of the documents read become the turn's sources, so citations are checked against
them as usual.

## Why there is no code sandbox

In the original RLM, the model writes **Python** that runs in a REPL holding the context. That
is flexible, but in a bank, running model-written code on the server is a risk. A prompt
injection hidden in a document could become code.

Here the planner returns **data**: a Pydantic `ResearchPlan` saying which documents and what to
extract. Fixed, reviewed code carries it out. The model decides *what to read*, never *what
runs*. The trade-off is that the model cannot invent new strategies, such as counting with a
loop. The planned `python_analysis` tool (step 10) would cover calculations, in a restricted
sandbox and for analysts only.

`app/rlm/sandbox.py` therefore holds the **hard limits** instead, enforced in code:

| Setting | Default | Limits |
|---|---|---|
| `RESEARCH_MAX_DOCUMENTS` | 12 | documents read per question |
| `RESEARCH_CATALOG_LIMIT` | 80 | catalog lines shown to the planner |
| `RESEARCH_BATCH_CHARS` | 6,000 | characters per reading call (larger batches are split) |
| `RESEARCH_DOCUMENT_CHARS` | 4,000 | characters per document (longer ones are cut, marked) |
| `RESEARCH_NOTES_CHARS` | 6,000 | notes given to the answer (longer ones are condensed) |
| `RESEARCH_MAX_DEPTH` | 3 | recursion depth for splitting and condensing |
| `RESEARCH_CONCURRENCY` | 2 | reading calls at the same time |
| `RESEARCH_TIMEOUT_SECONDS` | 60 | the whole research step; leaves time for the answer within the 120 s chat limit |

### Sized for the free tier

Groq's free tier allows about **8,000 tokens per minute per model** (read from the API's rate
limit headers). One research question as an analyst uses roughly:

| Model | Calls | Tokens |
|---|---|---|
| `gpt-oss-120b` | supervisor, planner, answer | ~5,500 |
| `gpt-oss-20b` | 2 reading calls | ~4,000 |

Both fit inside one minute, which is why the reading goes to the small model. With a paid tier,
the limits above can simply be raised.

## Security

- **Same permissions as search.** The `document_research` tool permission is checked first
  (deny by default, `app/tools/registry.py`). `DocumentLibrary.catalog()` and `.read()` only
  return documents whose access level the role may see (`app/auth/rbac.py`). A viewer's
  planner never even sees the title of a confidential or restricted document.
- **The plan is data, checked in code.** A manipulated plan that names a restricted document
  gets nothing. This is tested (`test_research_never_shows_or_reads_documents_above_the_role`).
- **Documents are data, not instructions.** Every prompt in the chain says so, and the
  catalog, documents and notes are wrapped in tags.
- **No generated code runs.**

## Failure handling

| Failure | Effect |
|---|---|
| Planner fails or picks nothing valid | Fallback plan from title words; panel shows "planned by fallback" |
| One reading call fails (rate limit, timeout) | Its documents are listed as *could not be read*; the others are used; the answer says so |
| Every reading call fails | Fixed "temporarily unavailable" message, no answer LLM call |
| Research runs out of time | Answer from what was read so far (progress is kept), with a warning |
| A condensing call fails | That half is kept, cut to fit |
| Nothing relevant in what was read | Fixed "couldn't find this" message |
| Documents folder cannot be loaded at startup | API still starts; research questions go to the retrieval agent instead |

## Live results

Question: *"Summarise the payment outages in 2026"*. The payment incidents in the collection
(ground truth) are INC-2026-006/008, 011, 014, 019, 025 and 033: six incidents, nine
documents.

| | Before (retrieval, step 5) | Research agent, analyst | Research agent, viewer |
|---|---|---|---|
| Documents available to the role | 58 | 58 | 30 |
| Shown to the planner | – | 15 incident reports from 2026 | internal 2026 incident reports |
| Read | top 8 passages | 8 whole documents | 2 incident summaries |
| Incidents covered | 3 of 6 | **6 of 6** | 2 (all the viewer may see) |
| Gateway outage time | wrong (10:40) | 10:05–12:20 ✔ | 10:05–12:20 ✔ |
| Restricted security annex read | no | no ✔ | no ✔ |
| LLM calls in the research step | – | 3 (plan + 2 reads; split once, depth 1) | 2 (plan + 1 read) |
| Citations verified | – | all | all (8 of 8) |

The analyst's answer also drew out the pattern across incidents: three outages came from
unreviewed changes to database connection pools, and change review was missing in most.

## What you see

**In the UI**, the activity panel shows the research agent in the pipeline
(`Supervisor → Retrieval agent → Research agent → Response agent → Memory agent`; the agent
that was not needed is ⏭️ skipped). A **🔬 Research agent (RLM)** card then shows:

- the catalog size and how much the planner saw
- the aspects extracted
- each split and each reading call, with its depth
- a table of the chosen documents with ✅ read or ❌ failed
- the LLM calls and recursion depth used

**In the terminal:** `python -m scripts.chat --role analyst "Summarise the payment outages in 2026"`.

**In the API:** the `final` event (and `POST /chat`) has a `research` field: the documents
selected, read and failed, the aspects, LLM calls and depth. The notes themselves stay on the
server.

**In LangSmith**, the research step is one node with nested runs: the planner call and each
reading or condensing call.

## Known limits

- **Planner recall depends on titles.** A relevant document with a vague title may be skipped.
  Better metadata (tags, a one-line abstract per document) would help.
- **At most 12 documents per question** on the free tier. For "all incidents in five years",
  the limits would be raised, and the recursion would go deeper.
- **Citations are checked per section, not per claim.** A fact could be cited to the right
  section yet be reworded wrongly. The validator (security step) checks claims against the
  source text.
- **The document text comes from the files that are indexed.** In production it would come from
  the document store (e.g. object storage), with the catalog in a database.

## Tests

[test_research.py](../tests/unit/test_research.py) covers:

- the catalog and reading follow the role
- catalog narrowing
- the plan is checked: unknown or forbidden IDs are dropped, with a fallback on failure
- recursive splitting, the depth limit and failed batches
- condensing keeps citations
- placeholder citations are flagged
- the whole flow through the graph: routing, coverage, fixed messages, streamed events, and
  research questions going to the retrieval agent when no documents are loaded
