"""Splits documents into sections ("chunks") for indexing.

Strategy: one chunk per "## " section, the document's own structure.
- Sections are meaningful units ("Root Cause", "Corrective Actions"), so a search returns
  exactly the part that answers the question, and citations can name the section.
- This supports the RLM approach in the brief: retrieve targeted sections instead of
  loading whole documents into the LLM.
- A section longer than max_chars is split at line breaks into parts, so no chunk is too
  big for the embedding model or the LLM prompt.

Trade-off: very short sections carry little meaning alone. Chunk.search_text adds the
document title and section heading to every chunk to make up for this.
"""

import re

from app.ingestion.models import Chunk, Document

_SECTION_HEADING = re.compile(r"^##\s+(.+?)\s*$")
_TITLE_HEADING = re.compile(r"^#\s+")
INTRO_SECTION = "Introduction"


def split_into_sections(body: str) -> list[tuple[str, str]]:
    """Return (heading, content) pairs. Text before the first "## " goes under "Introduction"."""
    sections: list[tuple[str, list[str]]] = [(INTRO_SECTION, [])]
    for line in body.split("\n"):
        heading = _SECTION_HEADING.match(line)
        if heading:
            sections.append((heading.group(1), []))
        elif not _TITLE_HEADING.match(line):  # the "# Title" line repeats the metadata title
            sections[-1][1].append(line)

    return [(heading, "\n".join(lines).strip()) for heading, lines in sections if "\n".join(lines).strip()]


def split_long_text(text: str, max_chars: int) -> list[str]:
    """Split text at line breaks into pieces of at most max_chars (hard-split very long lines)."""
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > max_chars:  # a single line longer than the limit
            if current:
                pieces.append(current)
                current = ""
            pieces.append(line[:max_chars])
            line = line[max_chars:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > max_chars:
            pieces.append(current)
            current = line
        else:
            current = candidate
    if current.strip():
        pieces.append(current)
    return [piece.strip() for piece in pieces if piece.strip()]


def chunk_document(document: Document, max_chars: int = 1500) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, content in split_into_sections(document.body):
        parts = split_long_text(content, max_chars)
        for part_number, part in enumerate(parts, start=1):
            section = heading if len(parts) == 1 else f"{heading} (part {part_number})"
            index = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{document.metadata.doc_id}#{index:02d}",
                    metadata=document.metadata,
                    section=section,
                    chunk_index=index,
                    text=part,
                    source_path=document.source_path,
                )
            )
    return chunks
