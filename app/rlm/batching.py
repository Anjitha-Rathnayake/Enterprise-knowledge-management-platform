"""Batching: documents as text for the readers, and how batches are split.

A reading call gets a batch of documents. If the batch is larger than the limit, it is split
into two halves (keeping documents whole), and each half gets its own call. The split is
recursive: a half that is still too large is split again (recursive_agent.py).

Halving instead of one-document-per-call keeps calls few (each call costs prompt overhead
and counts against the provider's rate limit), and related documents, which sit next to
each other in the plan, usually stay in the same batch.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from app.ingestion.models import Document
from app.rlm.explorer import as_sources
from app.rlm.sandbox import clip


@dataclass(frozen=True)
class DocumentText:
    doc_id: str
    title: str
    text: str  # header line + body, cut to the per-document limit


def document_text(document: Document, max_chars: int) -> DocumentText:
    """The document as the reader sees it: a header line, then each section under its exact
    citation label, e.g. "[INC-2026-014-RCA: Root Cause]". The labels are written by code, so
    the reader only has to copy them: the same sections the answer's citations are checked
    against."""
    m = document.metadata
    header = f"=== {m.doc_id} | {m.title} | {m.document_type} | {m.department} | {m.created_date} ==="
    sections = "\n".join(f"{chunk.citation}\n{chunk.text}" for chunk in as_sources(document))
    return DocumentText(m.doc_id, m.title, clip(f"{header}\n{sections}", max_chars))


def batch_chars(batch: Sequence[DocumentText]) -> int:
    return sum(len(document.text) for document in batch)


def split_in_half(batch: Sequence[DocumentText]) -> tuple[list[DocumentText], list[DocumentText]]:
    """Two halves of about equal size in characters, documents kept whole and in order."""
    total, running = batch_chars(batch), 0
    for index, document in enumerate(batch):
        running += len(document.text)
        if running >= total / 2:
            cut = max(1, min(index + 1, len(batch) - 1))
            return list(batch[:cut]), list(batch[cut:])
    return list(batch[:1]), list(batch[1:])


def join(batch: Sequence[DocumentText]) -> str:
    return "\n\n".join(document.text for document in batch)
