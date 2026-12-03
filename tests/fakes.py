"""Fakes shared by tests: a fake retriever, fake LLMs and a ready-to-use agent graph.

They replace Groq and Pinecone, so tests are fast, free and run offline, and check the
logic around the models: what is called, in which order, and with which role.
"""

import re
from datetime import date

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.store.memory import InMemoryStore

from app.agents.graph import AgentDependencies, build_graph, create_memory_checkpointer
from app.agents.state import AgentContext, SupervisorDecision, new_turn
from app.auth.rbac import AccessLevel, Role
from app.core.exceptions import VectorStoreError
from app.ingestion.models import Document, DocumentMetadata
from app.memory.short_term import thread_id
from app.retrieval.models import RetrievedChunk, SearchResult
from app.rlm.explorer import DocumentLibrary
from app.rlm.planner import ResearchPlan
from app.tools.knowledge_search import make_knowledge_search_tool
from app.tools.mcp_client import McpClient, make_mcp_tools
from app.tools.python_analysis import make_python_analysis_tool
from mcp_server.server import server as mcp_server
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


def document(doc_id: str, title: str, department: str, access: AccessLevel, day: str, body: str,
             document_type: str = "incident_report") -> Document:
    metadata = DocumentMetadata(doc_id=doc_id, title=title, document_type=document_type, department=department,
                                access_level=access, created_date=date.fromisoformat(day))
    return Document(metadata=metadata, body=body, source_path=f"{doc_id}.md")


def library() -> DocumentLibrary:
    """A small collection with every access level, for the research agent."""
    return DocumentLibrary([
        document("INC-2026-011-RCA", "QR Payment Outage - Root Cause Analysis", "payments", AccessLevel.CONFIDENTIAL,
                 "2026-02-15", "## Overview\nQR payments failed for 3 hours on 14 February 2026."),
        document("INC-2026-014-SUM", "Payment Gateway Outage - Incident Summary", "payments", AccessLevel.INTERNAL,
                 "2026-09-14", "## Overview\nCard payments failed between 10:05 and 12:20 on 12 September 2026."),
        document("INC-2026-014-SEC", "Payment Gateway Outage - Security Annex", "security", AccessLevel.RESTRICTED,
                 "2026-09-16", "## Findings\nNo evidence of an attack."),
        document("INC-2026-018-SUM", "Email Notification Outage - Incident Summary", "it_ops", AccessLevel.INTERNAL,
                 "2026-04-02", "## Overview\nEmails were delayed for a day."),
        document("POL-LEAVE-006", "Annual Leave Policy", "hr", AccessLevel.INTERNAL, "2026-01-05",
                 "## Rules\nStaff get 21 days of annual leave.", document_type="policy"),
    ])


_DOC_HEADER = re.compile(r"^=== ([A-Z0-9-]+) \| ([^|]+) \|", re.MULTILINE)


def fake_reader(messages, summary: str = "Earlier, the user asked about the payment outage.") -> AIMessage:
    """The small model: research notes (one cited line per document; anything not an incident
    is "not relevant"), condensed notes or a conversation summary, depending on the prompt."""
    system = str(messages[0].content)
    if "<documents>" in system:
        lines = []
        for doc_id, title in _DOC_HEADER.findall(system):
            if doc_id.startswith("INC-"):
                section = "Findings" if doc_id.endswith("-SEC") else "Overview"
                lines.append(f"{doc_id} {title.strip()}:\n- Read in full [{doc_id}: {section}]")
            else:
                lines.append(f"{doc_id}: not relevant")
        return AIMessage("\n".join(lines))
    if "<notes>" in system:
        notes = system.split("<notes>")[1].split("</notes>")[0]
        cited = sorted(set(re.findall(r"\[[A-Z0-9-]+: [^\]]+\]", notes)))
        return AIMessage("Condensed: " + " ".join(cited))
    return AIMessage(summary)


_CATALOG_ID = re.compile(r"^([A-Z0-9][A-Z0-9-]+) \|", re.MULTILINE)


def fake_planner(messages) -> ResearchPlan:
    """Chooses every document in the catalog it was shown (so tests see what it was shown)."""
    return ResearchPlan(documents=_CATALOG_ID.findall(str(messages[-1].content)),
                        aspects=["date", "root cause"], reasoning="Read every catalog entry.")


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
        research_planner=None,
        reader=None,
        documents=None,
        tool_calls=None,
        mcp=None,
        tool_llm=None,
    ):
        self.retriever = retriever or FakeRetriever()
        self.response_llm = FakeListChatModel(responses=[answer] * 50)
        self.small_llm_inputs: list = []  # the messages each small-model call received
        self.planner_inputs: list = []

        def small(messages):
            self.small_llm_inputs.append(messages)
            return reader(messages) if reader is not None else fake_reader(messages, summary)

        def plan(messages):
            self.planner_inputs.append(messages)
            return (research_planner or fake_planner)(messages)

        self.library = documents if documents is not None else library()

        # Tool agent: the real MCP tools, talking MCP to the real server object in-process
        # (no subprocess), and the real analysis tool. tool_calls: what the "LLM" chooses.
        self.tool_calls = tool_calls or []
        tools = [*make_mcp_tools(mcp or McpClient(mcp_server, timeout_seconds=10)),
                 make_python_analysis_tool(self.library)]

        def choose_tools(messages):
            if any(m.type == "tool" for m in messages):  # results are in: nothing more to call
                return AIMessage("Done.")
            calls = self.tool_calls(messages) if callable(self.tool_calls) else self.tool_calls
            return AIMessage("", tool_calls=[{"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(calls)])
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
            small_llm=RunnableLambda(small),
            research_planner_llm=RunnableLambda(plan),
            knowledge_search=make_knowledge_search_tool(self.retriever),
            tool_llm=RunnableLambda(tool_llm or choose_tools),
            tools=tools,
            library=self.library,
        )
        self.graph = build_graph(deps, checkpointer=checkpointer or create_memory_checkpointer(), store=self.store)

    async def ask(self, question: str, role: Role = Role.VIEWER, user_id: str = "u1", session_id: str = "s1") -> dict:
        context = AgentContext(user_id=user_id, role=role, session_id=session_id)
        config = {"configurable": {"thread_id": thread_id(user_id, session_id)}}
        return await self.graph.ainvoke(new_turn(question), config=config, context=context)
