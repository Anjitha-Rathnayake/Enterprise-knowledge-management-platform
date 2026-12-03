"""What the agents share while answering a question.

Two separate things are passed through the graph:

1. AgentContext: WHO is asking. Set once per request from the authenticated user and
   read-only for the whole run (LangGraph "runtime context"). Agents and tools can read the
   role but cannot change it, so the LLM has no way to raise its own permissions.

2. AgentState: WHAT is happening. Each node reads it and returns only the fields it changes:
       supervisor      -> plan
       retrieval_agent -> retrieved, retrieval
       response_agent  -> answer, citations, messages
   "messages" keeps the conversation. Its add_messages reducer APPENDS new messages instead of
   replacing the list, so earlier turns are kept. All other fields are replaced on every turn.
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


Intent = Literal["knowledge_question", "conversational", "out_of_scope"]


class SupervisorDecision(BaseModel):
    """What the supervisor LLM returns (structured output). Field descriptions guide the LLM."""

    intent: Intent = Field(
        description="knowledge_question: answerable from the bank's internal documents. "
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


class QueryPlan(SupervisorDecision):
    """The supervisor's decision plus what the code adds to it."""

    reference_ids: list[str] = Field(default_factory=list, description="IDs found in the question by pattern matching.")
    planned_by: Literal["llm", "fallback"] = "llm"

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
    answer: str
    citations: list[Citation]


def new_turn(question: str) -> dict:
    """Graph input for a new question: adds the message and clears the previous turn's results."""
    return {
        "messages": [HumanMessage(question)],
        "question": question,
        "plan": None,
        "retrieved": [],
        "retrieval": None,
        "answer": "",
        "citations": [],
    }
