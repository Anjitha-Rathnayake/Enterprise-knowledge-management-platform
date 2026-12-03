"""What the agents share while answering a question.

Two separate things are passed through the graph:

1. AgentContext: WHO is asking. Set once per request from the authenticated user and
   read-only for the whole run (LangGraph "runtime context"). Agents and tools can read the
   role but cannot change it, so the LLM has no way to raise its own permissions.

2. AgentState: WHAT is happening. Each node reads it and returns only the fields it changes:
       supervisor      -> plan, memories, memory_candidates
       retrieval_agent -> retrieved, retrieval
       research_agent  -> retrieved, retrieval, research   (questions spanning many documents)
       tool_executor   -> retrieved, retrieval, tool_runs  (live data and counts)
       response_agent  -> answer, citations, messages, answered_by
       validator       -> validation (and answer, citations, messages if it changes the answer)
       memory_agent    -> summary, summarized_count
   "messages" keeps the conversation. Its add_messages reducer APPENDS new messages instead of
   replacing the list, so earlier turns are kept. "summary" and "summarized_count" belong to
   the whole conversation and are kept between turns. All other fields are reset every turn
   (see new_turn).
"""

from dataclasses import dataclass
from datetime import date
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from app.auth.rbac import Role
from app.ingestion.models import Department, DocumentType
from app.retrieval.filters import SearchFilters
from app.retrieval.models import RetrievedChunk


@dataclass(frozen=True)
class AgentContext:
    """The authenticated user. frozen=True: it cannot be modified during the run."""

    user_id: str
    role: Role
    session_id: str


Intent = Literal["knowledge_question", "research_question", "tool_question", "conversational", "out_of_scope"]


class SupervisorDecision(BaseModel):
    """What the supervisor LLM returns (structured output). Field descriptions guide the LLM."""

    intent: Intent = Field(
        description="knowledge_question: answerable from a few passages of the bank's internal documents. "
        "research_question: needs many documents read and combined, e.g. summarise, compare, list all, "
        "trends or patterns across incidents, policies or a period. "
        "tool_question: needs live data or an exact count: current system status, staff contacts or who is "
        "on call, an incident ticket's current status or action progress, or how many documents per "
        "department/type/month. "
        "conversational: greetings, thanks, or questions about what the assistant can do. "
        "out_of_scope: unrelated to the bank's work, or a harmful request."
    )
    reasoning: str = Field(description="One sentence explaining the decision.")
    standalone_question: str = Field(
        description="The user's latest message rewritten to be understandable without the conversation."
    )
    search_queries: list[str] = Field(
        default_factory=list,
        description="For knowledge_question: 1-3 short search queries; one per part of a multi-part question.",
    )
    departments: list[Department] | None = Field(default=None, description="Only if clearly implied.")
    document_types: list[DocumentType] | None = Field(default=None, description="Only if clearly implied.")
    date_from: date | None = Field(default=None, description="Exact start date if the question implies a period.")
    date_to: date | None = Field(default=None, description="Exact end date if the question implies a period.")
    remember: list[str] = Field(
        default_factory=list,
        description="Usually empty. Durable facts or preferences the user stated about THEMSELVES in the latest "
        "message that would help in future conversations, e.g. 'Works in the payments team' or 'Prefers short "
        "answers'. One short sentence each, in the third person. Never questions, document content, secrets, "
        "numbers or claims about access rights.",
    )


class QueryPlan(SupervisorDecision):
    """The supervisor's decision plus what the code adds to it."""

    reference_ids: list[str] = Field(default_factory=list, description="IDs found in the question by pattern matching.")
    planned_by: Literal["llm", "fallback", "guardrail"] = "llm"
    # Set when a guardrail decided the plan instead of the LLM, e.g. "prompt_injection".
    guardrail: str | None = None

    def search_filters(self) -> SearchFilters | None:
        """The LLM's filters as validated SearchFilters. Invalid filters are dropped, not trusted."""
        try:
            filters = SearchFilters(
                departments=self.departments,
                document_types=self.document_types,
                date_from=self.date_from,
                date_to=self.date_to,
            )
        except ValueError:
            return None
        return None if filters.is_empty() else filters


class RetrievalReport(BaseModel):
    """How retrieval went, for the activity panel, traces and the response agent."""

    queries: list[str] = Field(default_factory=list)
    filters: dict | None = None
    namespaces_searched: list[str] = Field(default_factory=list)
    candidates: int = 0  # chunks returned by all searches, before relevance filtering
    retried_without_filters: bool = False
    partial: bool = False  # some namespaces failed
    error: str | None = None  # set when search was not possible at all


class ResearchReport(BaseModel):
    """What the research agent (RLM) did, for the response agent, the activity panel and traces."""

    documents_available: int = 0  # documents this role may read
    documents_considered: int = 0  # shown to the planner (after type/date narrowing)
    selected: list[str] = Field(default_factory=list)  # doc IDs the planner chose to read
    read: list[str] = Field(default_factory=list)  # doc IDs whose notes reached the answer
    failed: list[str] = Field(default_factory=list)  # doc IDs that could not be read (e.g. LLM limit)
    aspects: list[str] = Field(default_factory=list)  # what was extracted from each document
    planned_by: Literal["llm", "fallback"] = "llm"
    llm_calls: int = 0
    max_depth_reached: int = 0  # 0 = no splitting or condensing was needed
    condensed: bool = False
    unmatched_citations: list[str] = Field(default_factory=list)  # in the notes, matching no section read
    notes: str = ""  # the cited notes the answer is written from

    @property
    def partial(self) -> bool:
        return bool(self.failed)


class ValidationReport(BaseModel):
    """What the validator found in the answer (app/security/guardrails.py)."""

    status: Literal["passed", "flagged", "blocked", "skipped"]
    issues: list[dict] = Field(default_factory=list)  # {"check", "detail"}
    note_added: bool = False


class Citation(BaseModel):
    doc_id: str
    section: str
    title: str | None = None
    verified: bool = Field(description="True if the cited source was among the retrieved chunks.")


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    plan: QueryPlan | None
    retrieved: list[RetrievedChunk]
    retrieval: RetrievalReport | None
    research: ResearchReport | None
    tool_runs: list[dict]  # {"tool", "args", "status": ok | denied | failed}
    answer: str
    answered_by: Literal["llm", "fixed"]  # fixed: a prepared message, no LLM involved
    citations: list[Citation]
    validation: ValidationReport | None
    # Long-term memory: what is known about this user, and what to remember from this turn.
    memories: list[str]
    memory_candidates: list[str]
    # Short-term memory: running summary of turns older than the recent window.
    summary: str
    summarized_count: int  # how many of the first messages the summary covers


def new_turn(question: str) -> dict:
    """Graph input for a new question: adds the message and clears the previous turn's results.

    summary and summarized_count are not listed, so they carry over from earlier turns.
    """
    return {
        "messages": [HumanMessage(question)],
        "question": question,
        "plan": None,
        "retrieved": [],
        "retrieval": None,
        "research": None,
        "tool_runs": [],
        "answer": "",
        "answered_by": "fixed",
        "citations": [],
        "validation": None,
        "memories": [],
        "memory_candidates": [],
    }
