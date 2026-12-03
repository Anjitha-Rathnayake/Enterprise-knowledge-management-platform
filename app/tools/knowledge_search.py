"""Knowledge search tool: hybrid search over the indexed documents.

It is a LangChain tool, so:
- an LLM can call it (its argument schema is shown to the model),
- every call is traced in LangSmith as a "tool" run, with its arguments and results,
- its arguments are validated by Pydantic before the search runs (input validation).

Security: the user's role is NOT an argument. The tool reads it from the run's AgentContext,
which comes from the authenticated request and cannot be changed by the LLM. So even if a
prompt injection makes the model ask for restricted documents, the search only covers the
namespaces the real user may see. Without a context, the tool refuses (deny by default).

The tool returns two things (response_format="content_and_artifact"):
- content:  short text for an LLM to read,
- artifact: the full SearchResult object, used by the agents and the UI.
"""

from datetime import date

from langchain_core.tools import BaseTool, StructuredTool
from langgraph.runtime import get_runtime
from pydantic import BaseModel, Field

from app.agents.state import AgentContext
from app.core.exceptions import AuthorizationError
from app.ingestion.models import Department, DocumentType
from app.retrieval.filters import ReferenceId, SearchFilters
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.models import SearchResult

TOOL_NAME = "knowledge_search"


class KnowledgeSearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=500, description="What to search for, in plain words.")
    departments: list[Department] | None = Field(default=None, description="Only these departments.")
    document_types: list[DocumentType] | None = Field(default=None, description="Only these document types.")
    date_from: date | None = Field(default=None, description="Only documents created on or after this date.")
    date_to: date | None = Field(default=None, description="Only documents created on or before this date.")
    reference_ids: list[ReferenceId] | None = Field(
        default=None, description="Only these documents or incidents, e.g. INC-2026-014 or POL-LEAVE-006."
    )
    top_k: int = Field(default=6, ge=1, le=10, description="How many results to return.")


def format_for_llm(result: SearchResult) -> str:
    if not result.chunks:
        return "No matching documents found."
    lines = [f"{chunk.citation} {chunk.title} (score {chunk.score:.2f})\n{chunk.text}" for chunk in result.chunks]
    return "\n\n".join(lines)


def make_knowledge_search_tool(retriever: HybridRetriever) -> BaseTool:
    async def knowledge_search(
        query: str,
        departments: list[Department] | None = None,
        document_types: list[DocumentType] | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        reference_ids: list[str] | None = None,
        top_k: int = 6,
    ) -> tuple[str, SearchResult]:
        # Deny by default: no run context (or no user in it) means no search.
        try:
            runtime = get_runtime(AgentContext)
        except RuntimeError:
            runtime = None
        context = getattr(runtime, "context", None)
        if not isinstance(context, AgentContext):
            raise AuthorizationError("Search needs an authenticated user context.")

        filters = SearchFilters(
            departments=departments,
            document_types=document_types,
            date_from=date_from,
            date_to=date_to,
            reference_ids=reference_ids,
        )
        result = await retriever.search(query, context.role, filters=filters, top_k=top_k)
        return format_for_llm(result), result

    return StructuredTool.from_function(
        coroutine=knowledge_search,
        name=TOOL_NAME,
        description=(
            "Search the bank's internal documents (incident reports, architecture documents, runbooks, "
            "product specifications, policies, meeting notes). Returns relevant sections with citations."
        ),
        args_schema=KnowledgeSearchInput,
        response_format="content_and_artifact",
    )
