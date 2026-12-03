"""Tests for the research agent (RLM): what it may see, how the plan is checked, recursive
reading and condensing, partial failures, and the whole flow through the graph."""

from datetime import date

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.agents.prompts import LLM_UNAVAILABLE_MESSAGE, NOT_FOUND_MESSAGE
from app.agents.runner import run_chat_turn
from app.agents.state import AgentContext
from app.auth.rbac import Role
from app.core.exceptions import LLMServiceError
from app.retrieval.filters import SearchFilters
from app.rlm.aggregator import aggregate, drop_not_relevant
from app.rlm.batching import DocumentText, document_text, split_in_half
from app.rlm.explorer import DocumentLibrary, narrow
from app.rlm.planner import ResearchPlan, check_plan, fallback_plan, plan_research
from app.rlm.recursive_agent import ReadingProgress, RecursiveReader
from app.rlm.sandbox import ResearchLimits, clip
from tests.fakes import Harness, decision, fake_reader, library

RESEARCH = decision(
    intent="research_question",
    standalone_question="Summarise the payment outages in 2026",
    search_queries=["payment outages 2026"],
)


def limits(**overrides) -> ResearchLimits:
    values = dict(max_documents=12, catalog_limit=80, batch_chars=6000, document_chars=4000, notes_chars=6000,
                  max_depth=3, concurrency=2, timeout_seconds=30)
    return ResearchLimits(**(values | overrides))


def failing(_messages):
    raise LLMServiceError()


# --- Explorer: the catalog only holds what the role may read -----------------------------


def test_catalog_and_reading_follow_the_role():
    docs = library()

    assert {m.access_level.value for m in docs.catalog(Role.VIEWER)} == {"internal"}
    assert "INC-2026-014-SEC" not in [m.doc_id for m in docs.catalog(Role.ANALYST)]
    assert docs.read("INC-2026-014-SEC", Role.ANALYST) is None  # restricted
    assert docs.read("INC-2026-014-SEC", Role.ADMINISTRATOR) is not None
    assert docs.read("NOT-A-DOC", Role.ADMINISTRATOR) is None


def test_narrow_applies_types_and_dates_but_not_departments():
    catalog = library().catalog(Role.ADMINISTRATOR)
    filters = SearchFilters(document_types=["incident_report"], departments=["payments"], date_from=date(2026, 3, 1))

    ids = [m.doc_id for m in narrow(catalog, filters, limit=80)]

    # The it_ops incident stays: "payment outages" may be filed under another department.
    assert ids == ["INC-2026-018-SUM", "INC-2026-014-SUM", "INC-2026-014-SEC"]


def test_narrow_ignores_a_filter_that_leaves_nothing_and_keeps_the_newest():
    catalog = library().catalog(Role.ADMINISTRATOR)

    assert len(narrow(catalog, SearchFilters(date_from=date(2030, 1, 1)), limit=80)) == len(catalog)
    assert [m.doc_id for m in narrow(catalog, None, limit=2)] == ["INC-2026-014-SUM", "INC-2026-014-SEC"]


# --- Planner: its choice is checked in code -----------------------------------------------


def test_plan_drops_unknown_and_forbidden_ids_and_duplicates():
    catalog = library().catalog(Role.VIEWER)
    plan = ResearchPlan(
        documents=["inc-2026-014-sum", "INC-2026-014-SEC", "INC-9999-999", "INC-2026-014-SUM", "INC-2026-018-SUM"],
        aspects=["", "date"], reasoning="r",
    )

    checked = check_plan(plan, catalog, max_documents=5)

    assert checked.documents == ["INC-2026-014-SUM", "INC-2026-018-SUM"]  # restricted and invented IDs dropped
    assert checked.aspects == ["date"]
    assert check_plan(plan, catalog, max_documents=1).documents == ["INC-2026-014-SUM"]


async def test_planner_failure_falls_back_to_title_words():
    catalog = library().catalog(Role.ANALYST)

    plan = await plan_research(RunnableLambda(failing), "Summarise the payment outages", catalog, 12)

    assert plan.planned_by == "fallback"
    assert plan.documents[:2] == ["INC-2026-014-SUM", "INC-2026-011-RCA"]  # "payment" and "outage" match
    assert "POL-LEAVE-006" not in plan.documents


def test_fallback_plan_reads_nothing_when_no_title_matches():
    assert fallback_plan("quantum entanglement", library().catalog(Role.ANALYST), 12, "x").documents == []


# --- Batching, recursive reading and condensing -----------------------------------------


def text(doc_id: str, size: int) -> DocumentText:
    return DocumentText(doc_id, f"Title {doc_id}", f"=== {doc_id} | Title {doc_id} | x ===\n" + "y" * size)


def test_split_in_half_keeps_documents_whole_and_balanced():
    batch = [text("A-001", 100), text("B-001", 100), text("C-001", 100), text("D-001", 100)]

    first, second = split_in_half(batch)

    assert [d.doc_id for d in first] == ["A-001", "B-001"]
    assert [d.doc_id for d in second] == ["C-001", "D-001"]


def test_clip_marks_cut_text():
    assert clip("short", 100) == "short"
    assert len(clip("x" * 500, 100)) <= 100 and "cut" in clip("x" * 500, 100)


async def test_large_batches_are_split_recursively():
    calls = []

    def reader(messages):
        calls.append(messages)
        return fake_reader(messages)

    batch = [text(f"INC-2026-00{i}", 300) for i in range(1, 5)]
    progress = ReadingProgress()
    agent = RecursiveReader(RunnableLambda(reader), limits(batch_chars=400), node="research_agent")

    await agent.read("q", ["date"], batch, progress)

    assert len(calls) == 4  # 4 documents of ~340 characters, limit 400: one call each
    assert progress.max_depth == 2  # 4 -> 2 + 2 -> 1 + 1 + 1 + 1
    assert sorted(progress.read) == [d.doc_id for d in batch]
    assert progress.ordered_notes([d.doc_id for d in batch])[0].startswith("INC-2026-001")


async def test_depth_limit_stops_splitting():
    progress = ReadingProgress()
    agent = RecursiveReader(RunnableLambda(fake_reader), limits(batch_chars=400, max_depth=1), node="research_agent")

    await agent.read("q", ["date"], [text(f"INC-2026-00{i}", 300) for i in range(1, 5)], progress)

    assert progress.max_depth == 1
    assert progress.llm_calls == 2


async def test_a_failed_batch_is_recorded_and_the_others_continue():
    def reader(messages):
        if "INC-2026-001" in str(messages[0].content):
            raise LLMServiceError()
        return fake_reader(messages)

    progress = ReadingProgress()
    agent = RecursiveReader(RunnableLambda(reader), limits(batch_chars=400), node="research_agent")

    await agent.read("q", ["date"], [text("INC-2026-001", 300), text("INC-2026-002", 300)], progress)

    assert progress.failed == ["INC-2026-001"]
    assert progress.read == ["INC-2026-002"]


def test_not_relevant_lines_are_dropped():
    notes = "INC-1 Title:\n- fact [INC-1: Overview]\nPOL-LEAVE-006: not relevant\n**POL-X-1** - Not relevant."

    assert drop_not_relevant(notes) == "INC-1 Title:\n- fact [INC-1: Overview]"


async def test_long_notes_are_condensed_keeping_citations():
    notes = [f"INC-2026-00{i}:\n- " + "detail " * 60 + f"[INC-2026-00{i}: Overview]" for i in range(1, 5)]

    result = await aggregate(RunnableLambda(fake_reader), "q", notes, max_chars=600, max_depth=3, node="research_agent")

    assert result.condensed and result.llm_calls == 2  # two halves, shortened at the same time
    assert len(result.notes) <= 600
    assert all(f"[INC-2026-00{i}: Overview]" in result.notes for i in range(1, 5))


async def test_short_notes_need_no_extra_call():
    result = await aggregate(RunnableLambda(failing), "q", ["- fact [A-001: B]"], max_chars=600, max_depth=3,
                             node="research_agent")

    assert (result.notes, result.llm_calls, result.condensed) == ("- fact [A-001: B]", 0, False)


# --- The whole flow through the graph -----------------------------------------------------


async def test_research_question_reads_many_documents_and_answers_from_notes():
    harness = Harness(supervisor=RESEARCH,
                      answer="Two outages [INC-2026-011-RCA: Overview] [INC-2026-014-SUM: Overview].")

    result = await harness.ask("Summarise the payment outages in 2026", role=Role.ANALYST)

    research = result["research"]
    assert research.selected == ["POL-LEAVE-006", "INC-2026-011-RCA", "INC-2026-018-SUM", "INC-2026-014-SUM"]
    assert research.read == research.selected and not research.failed
    assert harness.retriever.calls == []  # whole documents were read, no top-k search
    system_prompt = harness.response_inputs[-1][0].content
    assert "[INC-2026-011-RCA: Overview]" in system_prompt  # the notes
    assert "not relevant" not in system_prompt
    assert "Read for this question: 4" in system_prompt  # the coverage
    assert all(c.verified for c in result["citations"])


async def test_research_never_shows_or_reads_documents_above_the_role():
    harness = Harness(supervisor=RESEARCH, research_planner=lambda _: ResearchPlan(
        documents=["INC-2026-014-SEC", "INC-2026-011-RCA", "INC-2026-014-SUM"], aspects=["x"], reasoning="injected"))

    result = await harness.ask("Summarise the payment outages", role=Role.VIEWER)

    catalog_shown = harness.planner_inputs[0][-1].content
    assert "Security Annex" not in catalog_shown and "QR Payment" not in catalog_shown
    assert result["research"].read == ["INC-2026-014-SUM"]  # the planner's other picks were refused
    read_text = " ".join(str(m[0].content) for m in harness.small_llm_inputs)
    assert "No evidence of an attack" not in read_text


async def test_research_with_every_reading_call_failing_gives_a_fixed_message():
    harness = Harness(supervisor=RESEARCH, reader=failing)

    result = await harness.ask("Summarise the payment outages", role=Role.ANALYST)

    assert result["answer"] == LLM_UNAVAILABLE_MESSAGE
    assert harness.response_calls == 0
    assert set(result["research"].failed) == set(result["research"].selected)


async def test_research_with_nothing_relevant_says_not_found():
    harness = Harness(supervisor=RESEARCH, research_planner=lambda _: ResearchPlan(
        documents=["POL-LEAVE-006"], aspects=["x"], reasoning="r"))

    result = await harness.ask("Summarise the payment outages", role=Role.ANALYST)

    assert result["answer"] == NOT_FOUND_MESSAGE


async def test_research_question_uses_retrieval_when_no_documents_are_loaded():
    harness = Harness(supervisor=RESEARCH, documents=DocumentLibrary([]))

    result = await harness.ask("Summarise the payment outages")

    assert result.get("research") is None
    assert len(harness.retriever.calls) == 1


async def test_research_events_are_streamed_for_the_activity_panel():
    harness = Harness(supervisor=RESEARCH)
    context = AgentContext(user_id="u1", role=Role.ANALYST, session_id="s1")

    events = [e async for e in run_chat_turn(harness.graph, "Summarise the payment outages", context)]

    kinds = [e.data["type"] for e in events if e.event == "activity" and e.data["node"] == "research_agent"]
    assert kinds[0] == "node_started" and "research_plan" in kinds and kinds[-1] == "research_done"
    final = next(e.data for e in events if e.event == "final")
    assert final["research"]["read"] and "notes" not in final["research"]


@pytest.mark.parametrize("intent", ["knowledge_question", "conversational"])
async def test_other_intents_do_not_use_research(intent):
    harness = Harness(supervisor=decision(intent=intent))

    result = await harness.ask("What caused the outage?")

    assert result.get("research") is None
    assert harness.planner_inputs == []



def test_reader_sees_each_section_under_its_citation_label():
    document = library().read("INC-2026-014-SUM", Role.VIEWER)

    assert "[INC-2026-014-SUM: Overview]\nCard payments failed" in document_text(document, 4000).text


async def test_citations_in_notes_that_match_no_section_are_flagged():
    def sloppy_reader(messages):
        if "<documents>" in str(messages[0].content):
            return AIMessage("INC-2026-014-SUM:\n- Failed [DOC-ID: Overview]\n- Down [INC-2026-014-SUM: Overview]")
        return fake_reader(messages)

    harness = Harness(supervisor=RESEARCH, reader=sloppy_reader)

    result = await harness.ask("Summarise the payment outages", role=Role.VIEWER)

    assert result["research"].unmatched_citations == ["DOC-ID: Overview"]
