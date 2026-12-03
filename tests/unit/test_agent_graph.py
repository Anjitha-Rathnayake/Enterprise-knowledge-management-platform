"""Tests for the agent graph: routing, retrieval behaviour, fixed answers and access control.

The LLMs and the retriever are fakes, so these tests are fast and run offline. They check the
logic around the models: what is called, in which order, and with which role.
"""

from datetime import date

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from app.agents.citations import extract_citations, normalize_citations
from app.agents.graph import AgentDependencies, build_graph, create_memory_checkpointer
from app.agents.nodes.supervisor import extract_reference_ids
from app.agents.prompts import NOT_FOUND_MESSAGE, OUT_OF_SCOPE_MESSAGE, SEARCH_UNAVAILABLE_MESSAGE
from app.agents.state import AgentContext, SupervisorDecision, new_turn
from app.auth.rbac import Role
from app.core.exceptions import LLMServiceError, VectorStoreError
from app.retrieval.models import RetrievedChunk, SearchResult
from app.tools.knowledge_search import make_knowledge_search_tool
from tests.conftest import make_settings


def chunk(doc_id: str, section: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{doc_id}#00", doc_id=doc_id, title=f"Title of {doc_id}", section=section, text="Pool exhausted.",
        document_type="incident_report", department="payments", access_level="internal",
        created_date="2026-09-15", source_path="x.md", score=score,
    )


class FakeRetriever:
    """Records each search (query, role, filters) and returns canned results."""

    def __init__(self, results=None, fail=False, empty_when_filtered=False):
        self.calls = []
        self.results = results if results is not None else [chunk("INC-2026-014-RCA", "Root Cause", 0.5)]
        self.fail = fail
        self.empty_when_filtered = empty_when_filtered

    async def search(self, query, role, filters=None, top_k=None):
        self.calls.append({"query": query, "role": role, "filters": filters})
        if self.fail:
            raise VectorStoreError()
        filtered = filters is not None and (filters.departments or filters.date_from)
        chunks = [] if (self.empty_when_filtered and filtered) else self.results
        return SearchResult(query=query, chunks=chunks, alpha=0.6, namespaces_searched=["internal"])


def decision(**overrides) -> SupervisorDecision:
    values = {
        "intent": "knowledge_question",
        "reasoning": "Asks about an incident.",
        "standalone_question": "What caused the payment gateway outage?",
        "search_queries": ["payment gateway outage root cause"],
    }
    return SupervisorDecision(**(values | overrides))


class Harness:
    def __init__(self, supervisor=None, answer="The pool was exhausted [INC-2026-014-RCA: Root Cause].", retriever=None):
        self.retriever = retriever or FakeRetriever()
        self.response_llm = FakeListChatModel(responses=[answer] * 5)
        self.response_calls = 0
        supervisor = supervisor or decision()
        supervisor_llm = supervisor if not isinstance(supervisor, SupervisorDecision) else RunnableLambda(lambda _: supervisor)

        def counting(messages):
            self.response_calls += 1
            return messages

        deps = AgentDependencies(
            settings=make_settings(),
            supervisor_llm=supervisor_llm,
            response_llm=RunnableLambda(counting) | self.response_llm,
            knowledge_search=make_knowledge_search_tool(self.retriever),
        )
        self.graph = build_graph(deps, checkpointer=create_memory_checkpointer())

    async def ask(self, question: str, role: Role = Role.VIEWER) -> dict:
        context = AgentContext(user_id="u1", role=role, session_id="s1")
        config = {"configurable": {"thread_id": "s1"}}
        return await self.graph.ainvoke(new_turn(question), config=config, context=context)


async def test_knowledge_question_goes_through_retrieval_and_cites_sources():
    harness = Harness()
    state = await harness.ask("What caused the payment gateway outage?")

    assert state["retrieval"].candidates == 1
    assert state["answer"].endswith("[INC-2026-014-RCA: Root Cause].")
    assert state["citations"][0].verified is True


async def test_search_uses_the_role_from_the_context_not_from_the_llm():
    harness = Harness()
    await harness.ask("What caused the outage?", role=Role.VIEWER)

    assert {call["role"] for call in harness.retriever.calls} == {Role.VIEWER}


async def test_out_of_scope_question_gets_fixed_answer_without_search_or_llm():
    harness = Harness(supervisor=decision(intent="out_of_scope", search_queries=[]))
    state = await harness.ask("Write me a poem about cats")

    assert state["answer"] == OUT_OF_SCOPE_MESSAGE
    assert harness.retriever.calls == []
    assert harness.response_calls == 0


async def test_conversational_message_skips_search():
    harness = Harness(supervisor=decision(intent="conversational", search_queries=[]), answer="Hello! How can I help?")
    state = await harness.ask("hi")

    assert state["answer"] == "Hello! How can I help?"
    assert harness.retriever.calls == []


async def test_no_relevant_sources_gives_not_found_without_calling_the_llm():
    retriever = FakeRetriever(results=[chunk("POL-LEAVE-006", "Rules", 0.05)])  # below the minimum score
    harness = Harness(retriever=retriever)
    state = await harness.ask("What is the lunch menu?")

    assert state["answer"] == NOT_FOUND_MESSAGE
    assert harness.response_calls == 0


async def test_empty_filtered_search_is_retried_without_filters():
    harness = Harness(
        supervisor=decision(departments=["hr"], date_from=date(2026, 1, 1)),
        retriever=FakeRetriever(empty_when_filtered=True),
    )
    state = await harness.ask("What caused the outage?")

    assert state["retrieval"].retried_without_filters is True
    assert harness.retriever.calls[-1]["filters"].is_empty()
    assert state["citations"][0].verified


async def test_search_outage_gives_graceful_message():
    harness = Harness(retriever=FakeRetriever(fail=True))
    state = await harness.ask("What caused the outage?")

    assert state["answer"] == SEARCH_UNAVAILABLE_MESSAGE
    assert state["retrieval"].error == "search_unavailable"


async def test_supervisor_failure_falls_back_to_plain_search():
    def broken(_):
        raise LLMServiceError()

    harness = Harness(supervisor=RunnableLambda(broken))
    state = await harness.ask("What caused the outage?")

    assert state["plan"].planned_by == "fallback"
    assert harness.retriever.calls[0]["query"] == "What caused the outage?"
    assert state["citations"]


async def test_incident_id_in_question_adds_an_id_restricted_search():
    harness = Harness(supervisor=decision(standalone_question="What happened in INC-2026-014?"))
    state = await harness.ask("What happened in inc-2026-014?")

    assert state["plan"].reference_ids == ["INC-2026-014"]
    id_searches = [call for call in harness.retriever.calls if call["filters"].reference_ids]
    assert id_searches[0]["filters"].reference_ids == ["INC-2026-014"]


async def test_follow_up_question_keeps_conversation_history():
    harness = Harness()
    await harness.ask("What caused the payment gateway outage?")
    state = await harness.ask("And who owns the corrective actions?")

    assert [message.type for message in state["messages"]] == ["human", "ai", "human", "ai"]


async def test_search_tool_refuses_without_user_context():
    tool = make_knowledge_search_tool(FakeRetriever())
    with pytest.raises(Exception, match="authenticated user context"):
        await tool.ainvoke({"query": "anything"})


def test_reference_id_extraction():
    assert extract_reference_ids("Compare inc-2026-014 with INC-2026-008-RCA and POL-LEAVE-006") == [
        "INC-2026-014",
        "INC-2026-008-RCA",
        "POL-LEAVE-006",
    ]
    assert extract_reference_ids("no ids here, just COVID-19") == []


def test_citations_are_normalized_and_checked():
    text = normalize_citations("Cause【INC-2026-014-RCA: Root Cause】 and [FAKE-001: Made Up].")
    citations = extract_citations(text, [chunk("INC-2026-014-RCA", "Root Cause", 0.5)])

    assert text == "Cause[INC-2026-014-RCA: Root Cause] and [FAKE-001: Made Up]."
    assert [(c.doc_id, c.verified) for c in citations] == [("INC-2026-014-RCA", True), ("FAKE-001", False)]


def test_every_search_query_gets_a_share_of_the_sources():
    from app.agents.nodes.retrieval import select_relevant

    def ranked(doc_id, sections, top):
        return [chunk(doc_id, s, top - i / 100).model_copy(update={"chunk_id": f"{doc_id}#{i}"}) for i, s in enumerate(sections)]

    root_cause = SearchResult(query="root cause", alpha=0.6, namespaces_searched=["internal"],
                              chunks=ranked("RCA", ["Root Cause", "Timeline", "Impact"], 0.6))
    actions = SearchResult(query="corrective actions", alpha=0.6, namespaces_searched=["internal"],
                           chunks=ranked("OTHER", ["Corrective Actions"], 0.3))
    settings = make_settings(agent_max_sources=2)

    selected = select_relevant([root_cause, actions], settings)

    assert {c.section for c in selected} == {"Root Cause", "Corrective Actions"}
