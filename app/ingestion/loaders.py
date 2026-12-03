"""Reads Markdown documents and their YAML headers from the documents folder.

Each file looks like:
    ---
    doc_id: "INC-2026-014-RCA"
    title: "Payment Gateway Outage - Root Cause Analysis"
    ...
    ---
    # Payment Gateway Outage - Root Cause Analysis
    ## Timeline
    ...

All files are checked before anything is returned. If any file is invalid, one error lists
every problem, so they can all be fixed in one go instead of one per run.
"""

import re
from pathlib import Path

import yaml
from pydantic import ValidationError

from app.ingestion.models import Document, DocumentMetadata

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.DOTALL)


class DocumentLoadError(ValueError):
    """One or more documents could not be loaded."""


def parse_document(text: str, source_path: str) -> Document:
    """Split a file into its YAML header and Markdown body, and validate the header."""
    text = text.replace("\r\n", "\n")
    match = _FRONT_MATTER.match(text)
    if not match:
        raise DocumentLoadError(f"{source_path}: missing YAML header between '---' lines")

    header, body = match.groups()
    try:
        raw_metadata = yaml.safe_load(header)  # safe_load never runs code embedded in YAML
        metadata = DocumentMetadata.model_validate(raw_metadata)
    except yaml.YAMLError as exc:
        raise DocumentLoadError(f"{source_path}: header is not valid YAML ({exc})") from exc
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise DocumentLoadError(f"{source_path}: invalid metadata ({problems})") from exc

    return Document(metadata=metadata, body=body.strip(), source_path=source_path)


def load_documents(root: str | Path) -> list[Document]:
    """Load every .md file under root (except README.md), sorted by path."""
    root = Path(root)
    if not root.is_dir():
        raise DocumentLoadError(f"Documents folder not found: {root}")

    documents: list[Document] = []
    problems: list[str] = []
    seen_ids: dict[str, str] = {}

    for path in sorted(root.rglob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        relative = path.relative_to(root).as_posix()
        try:
            document = parse_document(path.read_text(encoding="utf-8-sig"), relative)
        except DocumentLoadError as exc:
            problems.append(str(exc))
            continue

        doc_id = document.metadata.doc_id
        if doc_id in seen_ids:  # duplicate IDs would overwrite each other in the index
            problems.append(f"{relative}: doc_id {doc_id} is also used by {seen_ids[doc_id]}")
            continue
        seen_ids[doc_id] = relative
        documents.append(document)

    if problems:
        raise DocumentLoadError("Some documents are invalid:\n- " + "\n- ".join(problems))
    return documents
