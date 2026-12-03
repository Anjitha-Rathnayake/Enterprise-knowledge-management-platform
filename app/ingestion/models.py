"""Data models for documents and the chunks they are split into.

Document metadata is validated with Pydantic when files are loaded, so a document with a
missing or misspelled field (e.g. access_level: "secret") is rejected at ingestion time.
This matters for security: a wrong access level could expose a document to the wrong role.
"""

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from app.auth.rbac import AccessLevel

DocumentType = Literal[
    "incident_report", "architecture_doc", "runbook", "product_spec", "policy", "meeting_notes"
]
Department = Literal["payments", "it_ops", "security", "retail_products", "risk_compliance", "hr"]


class DocumentMetadata(BaseModel):
    """The YAML header at the top of every document."""

    doc_id: str = Field(pattern=r"^[A-Z0-9][A-Z0-9-]{2,40}$")
    title: str = Field(min_length=3, max_length=200)
    document_type: DocumentType
    department: Department
    access_level: AccessLevel
    created_date: date

    @property
    def family_id(self) -> str:
        """The ID shared by related documents.

        One incident can have several reports: INC-2026-014-SUM, -RCA and -SEC all belong to
        incident INC-2026-014. Other documents are their own family.
        """
        match = _INCIDENT_FAMILY.match(self.doc_id)
        return match.group(1) if match else self.doc_id


_INCIDENT_FAMILY = re.compile(r"^(INC-\d{4}-\d{3})")


class Document(BaseModel):
    metadata: DocumentMetadata
    body: str  # Markdown text after the YAML header
    source_path: str  # path relative to the documents folder, e.g. "incidents/INC-2026-014-RCA.md"


class Chunk(BaseModel):
    """One searchable piece of a document: usually one "## " section."""

    id: str  # "<doc_id>#<chunk_index>", stable across runs so re-ingesting overwrites, not duplicates
    metadata: DocumentMetadata
    section: str  # the section heading, e.g. "Root Cause"
    chunk_index: int
    text: str  # the section content
    source_path: str

    @property
    def search_text(self) -> str:
        """Text used for embeddings and keyword search.

        The document title and section heading are added in front of the content, because a
        short section such as "## Rules" means little on its own. With the title it becomes
        "Leave Policy / Rules", which both search methods can match.
        """
        return f"{self.metadata.title} ({self.metadata.doc_id})\nSection: {self.section}\n{self.text}"
