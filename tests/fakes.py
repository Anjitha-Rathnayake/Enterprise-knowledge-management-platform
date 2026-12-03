"""Fakes shared by tests: a fake retriever, fake LLMs and a ready-to-use agent graph.

They replace Groq and Pinecone, so tests are fast, free and run offline, and check the
logic around the models: what is called, in which order, and with which role.
"""

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from langgraph.store.memory import InMemoryStore

from app.agents.graph import AgentDependencies, build_graph, create_memory_checkpointer
from app.agents.state import AgentContext, SupervisorDecision, new_turn
from app.auth.rbac import Role
from app.core.exceptions import VectorStoreError
from app.memory.short_term import thread_id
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
    def __init__(
        self,
        supervisor=None,
        answer="The pool was exhausted [INC-2026-014-RCA: Root Cause].",
        retriever=None,
        summary="Earlier, the user asked about the payment outage.",
        store=None,
        settings=None,
        checkpointer=None,
    ):
        self.retriever = retriever or FakeRetriever()
        self.response_llm = FakeListChatModel(responses=[answer] * 50)
        self.summary_llm = FakeListChatModel(responses=[summary] * 50)
        self.response_calls = 0
        self.response_inputs: list = []  # the messages each response LLM call received
        self.store = store if store is not None else InMemoryStore()
        supervisor = supervisor or decision()
        supervisor_llm = supervisor if not isinstance(supervisor, SupervisorDecision) else RunnableLambda(lambda _: supervisor)

        def counting(messages):
            self.response_calls += 1
            self.response_inputs.append(messages)
            return messages

        deps = AgentDependencies(
            settings=settings or make_settings(),
            supervisor_llm=supervisor_llm,
            response_llm=RunnableLambda(counting) | self.response_llm,
            summary_llm=self.summary_llm,
            knowledge_search=make_knowledge_search_tool(self.retriever),
        )
        self.graph = build_graph(deps, checkpointer=checkpointer or create_memory_checkpointer(), store=self.store)

    async def ask(self, question: str, role: Role = Role.VIEWER, user_id: str = "u1", session_id: str = "s1") -> dict:
        context = AgentContext(user_id=user_id, role=role, session_id=session_id)
        config = {"configurable": {"thread_id": thread_id(user_id, session_id)}}
        return await self.graph.ainvoke(new_turn(question), config=config, context=context)
