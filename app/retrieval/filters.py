"""Search filters and how they become Pinecone metadata filters.

Filters narrow a search, e.g. "only payments incident reports since January 2026".
They are validated with Pydantic, because later the LLM will choose them when it calls the
search tool, and a tool's parameters must be checked before use (input validation).

Access control is NOT a filter here: it is enforced by which namespaces are queried
(see vector_store.py). Users and the LLM cannot widen their access by changing filters.
"""

from datetime import date
from typing import Any

from pydantic import BaseModel, model_validator

from app.ingestion.models import Department, DocumentType


def date_to_int(value: date) -> int:
    """2026-09-15 -> 20260915. Pinecone range filters ($gte, $lte) work on numbers, not strings."""
    return value.year * 10000 + value.month * 100 + value.day


class SearchFilters(BaseModel):
    departments: list[Department] | None = None
    document_types: list[DocumentType] | None = None
    date_from: date | None = None
    date_to: date | None = None
    doc_ids: list[str] | None = None

    @model_validator(mode="after")
    def _check_date_range(self) -> "SearchFilters":
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be on or before date_to")
        return self

    def to_pinecone(self) -> dict[str, Any] | None:
        conditions: dict[str, Any] = {}
        if self.departments:
            conditions["department"] = {"$in": list(self.departments)}
        if self.document_types:
            conditions["document_type"] = {"$in": list(self.document_types)}
        if self.doc_ids:
            conditions["doc_id"] = {"$in": list(self.doc_ids)}
        date_range: dict[str, int] = {}
        if self.date_from:
            date_range["$gte"] = date_to_int(self.date_from)
        if self.date_to:
            date_range["$lte"] = date_to_int(self.date_to)
        if date_range:
            conditions["created_date_int"] = date_range
        return conditions or None  # several keys in one filter are combined with AND
