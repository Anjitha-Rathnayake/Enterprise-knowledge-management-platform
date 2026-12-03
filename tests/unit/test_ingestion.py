"""Tests for loading documents and splitting them into chunks."""

import pytest

from app.ingestion.chunking import chunk_document, split_long_text
from app.ingestion.loaders import DocumentLoadError, load_documents, parse_document

VALID = """---
doc_id: "INC-2026-014-RCA"
title: "Payment Gateway Outage - Root Cause Analysis"
document_type: "incident_report"
department: "payments"
access_level: "confidential"
created_date: "2026-09-15"
---

# Payment Gateway Outage - Root Cause Analysis
Short intro line.
## Timeline
- 09:58 Change deployed.
## Root Cause
Pool exhausted.
"""


def test_parse_document_reads_metadata_and_body():
    document = parse_document(VALID, "incidents/INC-2026-014-RCA.md")

    assert document.metadata.doc_id == "INC-2026-014-RCA"
    assert document.metadata.access_level == "confidential"
    assert document.body.startswith("# Payment Gateway Outage")


def test_invalid_access_level_is_rejected():
    with pytest.raises(DocumentLoadError, match="access_level"):
        parse_document(VALID.replace('"confidential"', '"top-secret"'), "bad.md")


def test_missing_header_is_rejected():
    with pytest.raises(DocumentLoadError, match="missing YAML header"):
        parse_document("# Just a title\nNo metadata", "bad.md")


def test_load_documents_reports_all_problems_and_duplicates(tmp_path):
    (tmp_path / "a.md").write_text(VALID, encoding="utf-8")
    (tmp_path / "b.md").write_text(VALID, encoding="utf-8")  # same doc_id as a.md
    (tmp_path / "c.md").write_text("no header", encoding="utf-8")
    (tmp_path / "README.md").write_text("ignored", encoding="utf-8")

    with pytest.raises(DocumentLoadError) as error:
        load_documents(tmp_path)

    message = str(error.value)
    assert "also used by a.md" in message
    assert "c.md: missing YAML header" in message


def test_chunks_follow_sections_with_stable_ids():
    chunks = chunk_document(parse_document(VALID, "incidents/x.md"))

    assert [chunk.section for chunk in chunks] == ["Introduction", "Timeline", "Root Cause"]
    assert [chunk.id for chunk in chunks] == ["INC-2026-014-RCA#00", "INC-2026-014-RCA#01", "INC-2026-014-RCA#02"]
    assert "Section: Root Cause" in chunks[2].search_text
    assert chunks[2].search_text.startswith("Payment Gateway Outage - Root Cause Analysis")


def test_long_sections_are_split_into_parts():
    long_body = VALID.replace("Pool exhausted.", "\n".join(f"line {i} " + "x" * 40 for i in range(10)))
    chunks = chunk_document(parse_document(long_body, "x.md"), max_chars=120)

    root_cause_parts = [chunk for chunk in chunks if chunk.section.startswith("Root Cause")]
    assert len(root_cause_parts) > 1
    assert root_cause_parts[0].section == "Root Cause (part 1)"
    assert all(len(chunk.text) <= 120 for chunk in chunks)


def test_split_long_text_hard_splits_a_single_long_line():
    assert all(len(piece) <= 10 for piece in split_long_text("y" * 35, max_chars=10))


def test_real_knowledge_base_loads_without_errors():
    documents = load_documents("data/documents")

    assert len(documents) == 70
    assert {doc.metadata.access_level for doc in documents} == {"internal", "confidential", "restricted"}
