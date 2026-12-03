"""Explorer: the document collection as an environment the research agent can look around in.

The planner first sees only a CATALOG: one line per document with its ID, date, type,
department and title. No document text. That keeps the planning call small, and the model
then chooses what is worth reading, like a person scanning a shelf before opening books.

Access control is enforced HERE, in code, with the same rules as search (app/auth/rbac.py):
the catalog and read() only ever contain documents the user's role may see. The planner never
sees the title of a document the user may not open, and asking for one returns nothing.

The documents are the same Markdown files that are indexed into Pinecone. They are loaded
once when the API starts (70 short documents here). A larger collection would keep the
catalog in a database and read document text from object storage instead.
"""

from collections.abc import Sequence
from pathlib import Path

from app.auth.rbac import Role, allowed_access_levels
from app.ingestion.chunking import chunk_document
from app.ingestion.loaders import load_documents
from app.ingestion.models import Document, DocumentMetadata
from app.retrieval.filters import SearchFilters
from app.retrieval.models import RetrievedChunk


class DocumentLibrary:
    def __init__(self, documents: Sequence[Document]):
        self._documents = {document.metadata.doc_id: document for document in documents}

    @classmethod
    def from_folder(cls, root: str | Path) -> "DocumentLibrary":
        return cls(load_documents(root))

    def __len__(self) -> int:
        return len(self._documents)

    def catalog(self, role: Role) -> list[DocumentMetadata]:
        """Every document this role may read, oldest first. Unknown roles get nothing."""
        allowed = set(allowed_access_levels(role))
        visible = [d.metadata for d in self._documents.values() if d.metadata.access_level in allowed]
        return sorted(visible, key=lambda m: (m.created_date, m.doc_id))

    def read(self, doc_id: str, role: Role) -> Document | None:
        """The whole document, or None if it does not exist or the role may not read it."""
        document = self._documents.get(doc_id)
        if document is None or document.metadata.access_level not in allowed_access_levels(role):
            return None
        return document


def narrow(catalog: list[DocumentMetadata], filters: SearchFilters | None, limit: int) -> list[DocumentMetadata]:
    """The part of the catalog shown to the planner.

    The supervisor's document types and dates narrow it (e.g. "outages in 2026" -> incident
    reports dated 2026). Departments are NOT applied: "payment outages" may include an ATM
    or card outage filed under IT operations, so the planner decides that from the titles.
    A filter that leaves nothing is ignored. If the catalog is still too long, departments are
    applied as well, then the newest documents are kept.
    """
    entries = list(catalog)
    if filters is not None:
        narrowed = [m for m in entries if _matches(m, filters, departments=False)]
        entries = narrowed or entries
        if len(entries) > limit and filters.departments:
            entries = [m for m in entries if _matches(m, filters, departments=True)] or entries
    return entries[-limit:]  # sorted oldest first, so this keeps the newest


def _matches(metadata: DocumentMetadata, filters: SearchFilters, departments: bool) -> bool:
    if filters.document_types and metadata.document_type not in filters.document_types:
        return False
    if filters.date_from and metadata.created_date < filters.date_from:
        return False
    if filters.date_to and metadata.created_date > filters.date_to:
        return False
    return not (departments and filters.departments and metadata.department not in filters.departments)


def catalog_text(entries: Sequence[DocumentMetadata]) -> str:
    """One line per document, for the planner. Metadata only, never document text."""
    return "\n".join(
        f"{m.doc_id} | {m.created_date} | {m.document_type} | {m.department} | {m.title}" for m in entries
    )


def as_sources(document: Document) -> list[RetrievedChunk]:
    """A document read in full, as citable sections (the same sections search would return).

    They become the turn's sources, so citations in the answer can be checked against them.
    The score is 1.0: the section was read, not ranked.
    """
    m = document.metadata
    return [
        RetrievedChunk(
            chunk_id=chunk.id, doc_id=m.doc_id, title=m.title, section=chunk.section, text=chunk.text,
            document_type=m.document_type, department=m.department, access_level=m.access_level.value,
            created_date=m.created_date.isoformat(), source_path=document.source_path, score=1.0,
        )
        for chunk in chunk_document(document)
    ]
