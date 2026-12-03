"""Finding and checking citations in an answer.

The response agent is told to cite sources as [DOC-ID: Section]. gpt-oss sometimes uses
【DOC-ID: Section】 instead, and Unicode hyphens inside IDs, so these are normalised to
square brackets and plain hyphens.

A citation is "verified" when its document was actually retrieved for this question.
A citation to a document that was not retrieved is a likely hallucination. (The validator
step later uses this to block or flag answers.)
"""

import re
from collections.abc import Sequence

from app.agents.state import Citation
from app.retrieval.models import RetrievedChunk

# An optional "Source:" prefix ([Source: INC-1: Root Cause]) is accepted and dropped.
_CITATION = re.compile(r"[\[【]\s*(?:(?i:sources?)\s*:\s*)?([A-Z0-9][A-Z0-9-]{2,40})\s*:\s*([^\]】\n]{1,120}?)\s*[\]】]")


def strip_citations(text: str) -> str:
    """The text without its [DOC-ID: Section] citations."""
    return _CITATION.sub(" ", text)


# Unicode hyphens (U+2010 hyphen, U+2011 non-breaking hyphen) that gpt-oss sometimes writes
# instead of "-", which would hide "INC‑2026‑014" from the citation check.
_UNICODE_HYPHENS = str.maketrans({"‐": "-", "‑": "-"})


def normalize_citations(text: str) -> str:
    """【INC-1: Root Cause】 -> [INC-1: Root Cause]; INC‑1 (Unicode hyphens) -> INC-1."""
    text = text.translate(_UNICODE_HYPHENS)
    return _CITATION.sub(lambda match: f"[{match.group(1)}: {match.group(2)}]", text)


def extract_citations(text: str, retrieved: Sequence[RetrievedChunk]) -> list[Citation]:
    titles = {chunk.doc_id: chunk.title for chunk in retrieved}
    citations: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for doc_id, section in _CITATION.findall(text):
        key = (doc_id, section.strip())
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(doc_id=doc_id, section=key[1], title=titles.get(doc_id), verified=doc_id in titles)
        )
    return citations
