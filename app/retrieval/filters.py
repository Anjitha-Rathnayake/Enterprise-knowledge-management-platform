"""Search filters and how they become Pinecone metadata filters.

Filters narrow a search, e.g. "only payments incident reports since January 2026".
They are validated with Pydantic, because the LLM chooses them (supervisor plan, tool calls),
and a tool's parameters must be checked before use (input validation).

Access control is NOT a filter here: it is enforced by which namespaces are queried
(see vector_store.py). Users and the LLM cannot widen their access by changing filters.
"""

from datetime import date
from typing import Annotated, Any

from pydantic import BaseModel, StringConstraints, model_validator

from app.ingestion.models import Department, DocumentType

# A document or incident ID such as "INC-2026-014" or "POL-LEAVE-006".
ReferenceId = Annotated[str, StringConstraints(pattern=r"^[A-Z0-9][A-Z0-9-]{2,40}$")]


def date_to_int(value: date) -> int:
    """2026-09-15 -> 20260915. Pinecone range filters ($gte, $lte) work on numbers, not strings."""
    return value.year * 10000 + value.month * 100 + value.day


class SearchFilters(BaseModel):
    departments: list[Department] | None = None
    document_types: list[DocumentType] | None = None
    date_from: date | None = None
    date_to: date | None = None
    # Exact documents or incidents. "INC-2026-014" matches its summary, RCA and security annex.
    reference_ids: list[ReferenceId] | None = None

    @model_validator(mode="after")
    def _check_date_range(self) -> "SearchFilters":
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be on or before date_to")
        return self

    def is_empty(self) -> bool:
        return self.to_pinecone() is None

    def to_pinecone(self) -> dict[str, Any] | None:
        conditions: list[dict[str, Any]] = []
        if self.departments:
            conditions.append({"department": {"$in": list(self.departments)}})
        if self.document_types:
            conditions.append({"document_type": {"$in": list(self.document_types)}})
        if self.reference_ids:
            ids = list(self.reference_ids)
            conditions.append({"$or": [{"doc_id": {"$in": ids}}, {"doc_family": {"$in": ids}}]})
        date_range: dict[str, int] = {}
        if self.date_from:
            date_range["$gte"] = date_to_int(self.date_from)
        if self.date_to:
            date_range["$lte"] = date_to_int(self.date_to)
        if date_range:
            conditions.append({"created_date_int": date_range})

        if not conditions:
            return None
        return conditions[0] if len(conditions) == 1 else {"$and": conditions}
