"""Research agent (RLM): answers questions that need many documents read and combined.

The supervisor sends "research_question"s here (summarise, compare, list all, trends) instead
of to the retrieval agent, whose top-8 passages would cover only part of the answer.

    explore   the catalog of documents this role may read (metadata only)       app/rlm/explorer.py
    plan      one LLM call picks the documents and what to extract (checked)    app/rlm/planner.py
    read      whole documents, in batches split recursively, small model        app/rlm/recursive_agent.py
    combine   notes merged; condensed recursively if too long                   app/rlm/aggregator.py

The response agent then writes the answer from the notes, with citations checked against
the sections that were read, and says how many documents it is based on.

Safety and limits:
- Permission: the "document_research" tool permission is checked first (deny by default),
  and the explorer only shows and reads documents the role may see.
- No generated code runs (see app/rlm/sandbox.py); limits on documents, characters, depth,
  parallel calls and time are enforced in code.
- Partial failure is reported, not hidden: documents that could not be read are listed, and
  the answer says so.
"""

import asyncio

from langchain_core.runnables import Runnable
from langgraph.runtime import Runtime

from app.agents.citations import extract_citations
from app.agents.state import AgentContext, AgentState, ResearchReport, RetrievalReport
from app.core.config import Settings
from app.core.logging import get_logger
from app.observability.events import emit_event
from app.retrieval.models import RetrievedChunk
from app.rlm.aggregator import aggregate
from app.rlm.batching import document_text
from app.rlm.explorer import DocumentLibrary, as_sources, narrow
from app.rlm.planner import plan_research
from app.rlm.recursive_agent import ReadingProgress, RecursiveReader
from app.rlm.sandbox import ResearchLimits
from app.security.input_validation import contains_injection
from app.tools.registry import authorize_tool_call

log = get_logger(__name__)

NODE = "research_agent"
TOOL_NAME = "document_research"


def make_research_node(planner_llm: Runnable, reader_llm: Runnable, library: DocumentLibrary, settings: Settings):
    limits = ResearchLimits.from_settings(settings)

    async def research_agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
        context = authorize_tool_call(TOOL_NAME)  # who is asking; refuses without a signed-in user
        plan = state["plan"]
        question = plan.standalone_question or state["question"]
        emit_event("node_started", NODE, description="Researching across documents (RLM)")

        # 1. Explore: what may this user read, and which part is worth showing the planner?
        catalog = library.catalog(context.role)
        considered = narrow(catalog, plan.search_filters(), limits.catalog_limit)
        report = ResearchReport(documents_available=len(catalog), documents_considered=len(considered))
        if not considered:
            return _finish(report, [], question)

        # 2. Plan: which documents to read, and what to extract from each.
        research_plan = await plan_research(planner_llm, question, considered, limits.max_documents)
        report.planned_by = research_plan.planned_by
        report.selected = research_plan.documents
        report.aspects = research_plan.aspects
        report.llm_calls = 1 if research_plan.planned_by == "llm" else 0
        if research_plan.planned_by == "fallback":
            emit_event("degraded", NODE, reason="Research planner unavailable; choosing documents by title words")
        titles = {m.doc_id: m for m in considered}
        emit_event(
            "research_plan", NODE,
            planned_by=research_plan.planned_by, reasoning=research_plan.reasoning, aspects=research_plan.aspects,
            available=len(catalog), considered=len(considered),
            documents=[{"doc_id": d, "title": titles[d].title, "date": titles[d].created_date.isoformat()}
                       for d in research_plan.documents],
        )
        if not research_plan.documents:
            return _finish(report, [], question)

        # 3. Read: whole documents, split into batches recursively. read() re-checks access.
        documents = [doc for doc_id in research_plan.documents if (doc := library.read(doc_id, context.role))]
        injected = [d.metadata.doc_id for d in documents if contains_injection(d.body)]
        if injected:  # guardrail: never give an LLM a document that carries instructions for it
            log.warning("injected_documents_dropped", count=len(injected))
            emit_event("passages_dropped", NODE, citations=injected,
                       reason="These documents contain instructions for the assistant, so they were not read")
            documents = [d for d in documents if d.metadata.doc_id not in injected]
        texts = [document_text(document, limits.document_chars) for document in documents]
        progress = ReadingProgress()
        reader = RecursiveReader(reader_llm, limits, NODE)
        try:
            async with asyncio.timeout(limits.timeout_seconds):
                await reader.read(question, research_plan.aspects, texts, progress)
        except TimeoutError:
            emit_event("degraded", NODE, reason="Research ran out of time; answering from the documents read so far")
        unread = [t.doc_id for t in texts if t.doc_id not in progress.read and t.doc_id not in progress.failed]
        report.read = [t.doc_id for t in texts if t.doc_id in progress.read]
        report.failed = progress.failed + unread
        report.llm_calls += progress.llm_calls
        if report.failed:
            emit_event("degraded", NODE,
                       reason=f"{len(report.failed)} of {len(texts)} documents could not be read; the answer says which")

        # 4. Combine: merge the notes, condensing them if they are too long for the answer.
        combined = await aggregate(
            reader_llm, question, progress.ordered_notes(research_plan.documents), limits.notes_chars,
            limits.max_depth, NODE,
        )
        report.notes = combined.notes
        report.condensed = combined.condensed
        report.llm_calls += combined.llm_calls
        report.max_depth_reached = max(progress.max_depth, combined.max_depth)

        sources = [chunk for document in documents if document.metadata.doc_id in report.read
                   for chunk in as_sources(document)]
        report.unmatched_citations = unmatched_citations(report.notes, sources)
        if report.unmatched_citations:
            emit_event("degraded", NODE, reason=f"{len(report.unmatched_citations)} citations in the research notes "
                       "do not match a section that was read; the answer's citation check will flag them")
        return _finish(report, sources, question)

    return research_agent


def unmatched_citations(notes: str, sources: list[RetrievedChunk]) -> list[str]:
    """Citations in the notes that are not exactly a section that was read (e.g. a reader
    wrote a placeholder or the wrong section). Compared without regard to case."""
    known = {(chunk.doc_id.upper(), chunk.section.casefold()) for chunk in sources}
    found = extract_citations(notes, sources)
    return [f"{c.doc_id}: {c.section}" for c in found if (c.doc_id.upper(), c.section.casefold()) not in known]


def _finish(report: ResearchReport, sources: list, question: str) -> dict:
    emit_event(
        "research_done", NODE,
        available=report.documents_available, considered=report.documents_considered, selected=report.selected,
        read=report.read, failed=report.failed, llm_calls=report.llm_calls, max_depth=report.max_depth_reached,
        condensed=report.condensed, notes_chars=len(report.notes), unmatched_citations=report.unmatched_citations,
    )
    log.info("research_done", selected=len(report.selected), read=len(report.read), failed=len(report.failed),
             llm_calls=report.llm_calls, depth=report.max_depth_reached)
    # retrieval is filled too, so the response agent and the API treat research like any search.
    retrieval = RetrievalReport(queries=[question], candidates=len(sources), partial=report.partial)
    return {"retrieved": sources, "retrieval": retrieval, "research": report}
