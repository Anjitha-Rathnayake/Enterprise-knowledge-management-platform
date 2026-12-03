"""Retrieval agent: runs the supervisor's searches and picks the evidence for the answer.

1. Runs every planned search query through the knowledge_search TOOL, all at the same time.
   (Going through the tool means each search is traced as a tool call, with its arguments.)
2. If the question names an incident or document ID, adds a search restricted to that ID.
3. Merges the results, drops weak matches (below RETRIEVAL_MIN_SCORE), and keeps at most
   a few chunks per document, so the answer draws on several documents.
4. Self-correction: if filtered searches found nothing relevant, the filters were probably
   too narrow (e.g. the wrong department), so it searches once more without them.
5. If search is down, it records the error instead of failing, and the response agent
   tells the user. If only some searches fail, it continues with the rest.
6. Guardrail: a passage that carries instructions for the assistant (indirect prompt
   injection) is dropped before the response agent's LLM reads it.
"""

import asyncio
import uuid
from collections.abc import Sequence

from langchain_core.tools import BaseTool
from langgraph.runtime import Runtime

from app.agents.state import AgentContext, AgentState, RetrievalReport
from app.core.config import Settings
from app.core.exceptions import AppError, AuthorizationError
from app.core.logging import get_logger
from app.observability.events import emit_event
from app.retrieval.filters import SearchFilters
from app.retrieval.hybrid import limit_per_document
from app.retrieval.models import RetrievedChunk, SearchResult
from app.security.input_validation import screen_passages

log = get_logger(__name__)

NODE = "retrieval_agent"


async def call_search_tool(tool: BaseTool, query: str, filters: SearchFilters | None, top_k: int) -> SearchResult:
    args = {"query": query, "top_k": top_k}
    if filters:
        args.update(filters.model_dump(exclude_none=True))
    shown_filters = filters.model_dump(exclude_none=True, mode="json") if filters else {}
    emit_event("tool_call", NODE, tool=tool.name, args={"query": query, **shown_filters})
    # Calling with a "tool_call" dict returns a ToolMessage whose artifact is the SearchResult.
    message = await tool.ainvoke({"type": "tool_call", "id": f"call_{uuid.uuid4().hex[:12]}", "name": tool.name, "args": args})
    return message.artifact


async def run_searches(
    tool: BaseTool, searches: Sequence[tuple[str, SearchFilters | None]], top_k: int
) -> tuple[list[SearchResult], int]:
    """Run searches concurrently. Returns the successful results and the number that failed."""
    outcomes = await asyncio.gather(
        *(call_search_tool(tool, query, filters, top_k) for query, filters in searches), return_exceptions=True
    )
    results = [outcome for outcome in outcomes if isinstance(outcome, SearchResult)]
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            log.warning("search_failed", error_type=type(outcome).__name__, error=str(outcome)[:200])
            # Only service failures (search down, timeout) are tolerated. Access-control errors
            # and programming errors must stop the run, never be treated as "no results".
            if isinstance(outcome, AuthorizationError) or not isinstance(outcome, AppError):
                raise outcome
    return results, len(outcomes) - len(results)


def select_relevant(results: Sequence[SearchResult], settings: Settings) -> list[RetrievedChunk]:
    """Pick the sources for the answer, giving every search query its fair share.

    Round-robin: take each query's best chunk, then each query's second best, and so on.
    Ranking all chunks together instead would let one part of a multi-part question
    ("root cause AND corrective actions") take every slot and leave the other part without
    evidence. Weak chunks (below the minimum score) are never used.
    """
    per_query = [
        [chunk for chunk in limit_per_document(result.chunks, settings.retrieval_max_chunks_per_doc)
         if chunk.score >= settings.retrieval_min_score]
        for result in results
    ]
    selected: dict[str, RetrievedChunk] = {}
    for rank in range(max((len(chunks) for chunks in per_query), default=0)):
        for chunks in per_query:
            if rank < len(chunks) and chunks[rank].chunk_id not in selected:
                selected[chunks[rank].chunk_id] = chunks[rank]
            if len(selected) == settings.agent_max_sources:
                break
        if len(selected) == settings.agent_max_sources:
            break
    return sorted(selected.values(), key=lambda chunk: chunk.score, reverse=True)


def make_retrieval_node(search_tool: BaseTool, settings: Settings):
    async def retrieval_agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
        plan = state["plan"]
        filters = plan.search_filters()
        searches: list[tuple[str, SearchFilters | None]] = [(query, filters) for query in plan.search_queries]
        if plan.reference_ids:
            searches.append((plan.standalone_question, SearchFilters(reference_ids=plan.reference_ids)))

        emit_event("node_started", NODE, description=f"Searching documents ({len(searches)} searches)")
        top_k = settings.agent_max_sources
        results, failed = await run_searches(search_tool, searches, top_k)
        chunks = select_relevant(results, settings)

        retried = False
        if not chunks and filters is not None and results:
            retried = True
            emit_event("retrieval_retry", NODE, reason="No relevant results with filters, searching again without them")
            retry_results, retry_failed = await run_searches(search_tool, [(q, None) for q in plan.search_queries], top_k)
            results, failed = results + retry_results, failed + retry_failed
            chunks = select_relevant(results, settings)

        chunks, dropped = screen_passages(chunks)
        if dropped:
            log.warning("injected_passages_dropped", count=len(dropped))
            emit_event("passages_dropped", NODE, citations=dropped,
                       reason="These passages contain instructions for the assistant, so they were not used")

        report = RetrievalReport(
            queries=[query for query, _ in searches],
            filters=filters.model_dump(exclude_none=True, mode="json") if filters else None,
            namespaces_searched=sorted({ns for result in results for ns in result.namespaces_searched}),
            candidates=sum(len(result.chunks) for result in results),
            retried_without_filters=retried,
            partial=failed > 0 or any(result.is_partial for result in results),
            error="search_unavailable" if not results else None,
        )
        emit_event(
            "retrieval_done",
            NODE,
            status="failed" if report.error else ("partial" if report.partial else "ok"),
            sources=[{"citation": c.citation, "title": c.title, "score": round(c.score, 3)} for c in chunks],
            candidates=report.candidates,
            namespaces=report.namespaces_searched,
            retried_without_filters=retried,
        )
        log.info("retrieval_done", sources=len(chunks), candidates=report.candidates, error=report.error)
        return {"retrieved": chunks, "retrieval": report}

    return retrieval_agent
