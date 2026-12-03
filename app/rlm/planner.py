"""Planner: one LLM call that looks at the catalog and decides what to read.

It returns a ResearchPlan: the documents to read and the points ("aspects") to extract from
each, so the notes from different documents line up and can be combined.

The plan is checked in code, never trusted:
- IDs not in the user's catalog are dropped (invented IDs, or a document the role may not
  read). So a manipulated plan cannot reach a forbidden document.
- At most ResearchLimits.max_documents are kept.
If the LLM fails, or chooses nothing usable, a simple keyword plan is used instead
(graceful degradation): the catalog entries whose titles share the most words with the
question.
"""

import re
from collections.abc import Sequence
from typing import Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field, ValidationError

from app.agents.prompts import RESEARCH_PLANNER_PROMPT, today
from app.core.exceptions import LLMServiceError
from app.core.logging import get_logger
from app.ingestion.models import DocumentMetadata
from app.llm.client import ainvoke_llm
from app.rlm.explorer import catalog_text

log = get_logger(__name__)

DEFAULT_ASPECTS = ["what the document says that answers the question"]
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = {"the", "and", "for", "all", "our", "with", "this", "that", "what", "were", "was", "are", "last",
              "year", "summarise", "summarize", "summary", "compare", "list", "across", "about", "from", "give"}


class ResearchPlan(BaseModel):
    """What the planner LLM returns (structured output)."""

    documents: list[str] = Field(description="IDs of catalog documents to read, most relevant first.")
    aspects: list[str] = Field(description="2-6 short points to extract from every document.")
    reasoning: str = Field(description="One sentence on what was chosen and why.")


class CheckedPlan(ResearchPlan):
    """The plan after the checks in code, and who made it."""

    planned_by: Literal["llm", "fallback"] = "llm"


async def plan_research(
    llm: Runnable, question: str, catalog: Sequence[DocumentMetadata], max_documents: int
) -> CheckedPlan:
    """The checked plan. Falls back to a keyword plan if the LLM fails or picks nothing valid."""
    messages = [
        SystemMessage(RESEARCH_PLANNER_PROMPT.format(today=today(), max_documents=max_documents)),
        HumanMessage(f"Question: {question}\n\nCatalog:\n{catalog_text(catalog)}"),
    ]
    try:
        plan = await ainvoke_llm(llm, messages)
    except (LLMServiceError, OutputParserException, ValidationError) as exc:
        log.warning("research_planner_fallback", error_type=type(exc).__name__)
        return fallback_plan(question, catalog, max_documents, "The planner was unavailable")

    checked = check_plan(plan, catalog, max_documents)
    if not checked.documents:
        return fallback_plan(question, catalog, max_documents, "The planner chose no known documents")
    return checked


def check_plan(plan: ResearchPlan, catalog: Sequence[DocumentMetadata], max_documents: int) -> CheckedPlan:
    """Keep only catalog IDs (in the catalog's spelling), without duplicates, up to the limit."""
    known = {m.doc_id.upper(): m.doc_id for m in catalog}
    documents = list(dict.fromkeys(known[d.strip().upper()] for d in plan.documents if d.strip().upper() in known))
    dropped = len(plan.documents) - len(documents)
    if dropped:
        log.warning("research_plan_unknown_ids", dropped=dropped)
    aspects = [a.strip() for a in plan.aspects if a.strip()][:6] or DEFAULT_ASPECTS
    return CheckedPlan(documents=documents[:max_documents], aspects=aspects, reasoning=plan.reasoning)


def fallback_plan(
    question: str, catalog: Sequence[DocumentMetadata], max_documents: int, why: str
) -> CheckedPlan:
    """Rank catalog entries by words shared with the question; newest first on ties."""
    words = {w for w in _WORD.findall(question.lower()) if len(w) > 2 and w not in _STOPWORDS}
    stems = {w.rstrip("s") for w in words}

    def overlap(m: DocumentMetadata) -> int:
        text = f"{m.title} {m.document_type} {m.department}".lower().replace("_", " ")
        return len(stems & {w.rstrip("s") for w in _WORD.findall(text)})

    ranked = sorted(catalog, key=lambda m: (overlap(m), m.created_date), reverse=True)
    chosen = [m.doc_id for m in ranked if overlap(m) > 0][:max_documents]
    return CheckedPlan(
        documents=chosen,
        aspects=DEFAULT_ASPECTS,
        reasoning=f"{why}, so documents whose titles match the question's words are read.",
        planned_by="fallback",
    )
