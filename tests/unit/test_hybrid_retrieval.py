"""Tests for hybrid search, role-based namespaces and filters, using fakes instead of Pinecone."""

from datetime import date
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.auth.rbac import Role, allowed_access_levels
from app.core.exceptions import AuthorizationError, InvalidRequestError, VectorStoreError
from app.retrieval.filters import SearchFilters
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse import BM25Encoder


class FakeEmbedder:
    async def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def make_match(chunk_id: str, score: float, access_level: str):
    return SimpleNamespace(
        id=chunk_id,
        score=score,
        values=[score, 0.0],
        sparse_values=None,
        metadata={"doc_id": chunk_id.split("#")[0], "section": "Root Cause", "access_level": access_level},
    )


class FakeStore:
    """Returns canned matches per namespace and records every query it receives."""

    def __init__(self, failing: set[str] | None = None):
        self.failing = failing or set()
        self.calls: list[dict] = []
        self.matches = {
            "internal": [make_match("INC-1-SUM#00", 0.70, "internal")],
            "confidential": [make_match("INC-1-RCA#01", 0.90, "confidential")],
            "restricted": [make_match("INC-1-SEC#00", 0.80, "restricted")],
        }

    async def query(self, namespace, dense, sparse, top_k, metadata_filter):
        self.calls.append({"namespace": namespace, "dense": dense, "sparse": sparse, "filter": metadata_filter})
        if namespace in self.failing:
            raise VectorStoreError()
        return self.matches[namespace]


def make_retriever(store: FakeStore, alpha: float = 0.6) -> HybridRetriever:
    encoder = BM25Encoder().fit(["payment gateway outage", "leave policy"])
    return HybridRetriever(store=store, embedder=FakeEmbedder(), sparse_encoder=encoder, alpha=alpha, top_k=5)


def test_role_access_levels():
    assert allowed_access_levels(Role.VIEWER) == ("internal",)
    assert allowed_access_levels(Role.ANALYST) == ("internal", "confidential")
    assert "restricted" in allowed_access_levels(Role.ADMINISTRATOR)


async def test_viewer_only_searches_internal_namespace():
    store = FakeStore()
    result = await make_retriever(store).search("payment outage", Role.VIEWER)

    assert [call["namespace"] for call in store.calls] == ["internal"]
    assert {chunk.access_level for chunk in result.chunks} == {"internal"}


async def test_administrator_results_are_merged_and_ranked_across_namespaces():
    result = await make_retriever(FakeStore()).search("payment outage", Role.ADMINISTRATOR)

    assert [chunk.chunk_id for chunk in result.chunks] == ["INC-1-RCA#01", "INC-1-SEC#00", "INC-1-SUM#00"]
    assert result.chunks[0].citation == "[INC-1-RCA: Root Cause]"


async def test_one_document_cannot_fill_all_results():
    store = FakeStore()
    store.matches["internal"] = [make_match(f"BIG-DOC#{i:02d}", 0.9 - i / 100, "internal") for i in range(6)] + [
        make_match("OTHER-DOC#00", 0.5, "internal")
    ]
    retriever = make_retriever(store)
    retriever._max_chunks_per_doc = 2

    result = await retriever.search("payment", Role.VIEWER)

    assert [chunk.chunk_id for chunk in result.chunks] == ["BIG-DOC#00", "BIG-DOC#01", "OTHER-DOC#00"]


async def test_vectors_are_weighted_by_alpha():
    store = FakeStore()
    await make_retriever(store, alpha=0.6).search("payment gateway", Role.VIEWER)

    call = store.calls[0]
    assert call["dense"] == pytest.approx([0.6, 0.0])
    assert sum(call["sparse"].values) == pytest.approx(0.4)  # query weights sum to 1, times (1 - alpha)


async def test_query_with_no_known_keywords_falls_back_to_meaning_only():
    store = FakeStore()
    result = await make_retriever(store).search("zebra", Role.VIEWER)

    assert result.alpha == 1.0
    assert store.calls[0]["sparse"] is None


async def test_one_failed_namespace_returns_partial_results():
    result = await make_retriever(FakeStore(failing={"confidential"})).search("payment", Role.ANALYST)

    assert result.is_partial
    assert result.failed_namespaces == ["confidential"]
    assert [chunk.chunk_id for chunk in result.chunks] == ["INC-1-SUM#00"]


async def test_all_namespaces_failing_raises():
    with pytest.raises(VectorStoreError):
        await make_retriever(FakeStore(failing={"internal"})).search("payment", Role.VIEWER)


async def test_filters_are_passed_to_every_namespace():
    store = FakeStore()
    filters = SearchFilters(departments=["payments"], document_types=["incident_report"], date_from=date(2026, 1, 1))
    await make_retriever(store).search("payment", Role.ANALYST, filters=filters)

    expected = {
        "$and": [
            {"department": {"$in": ["payments"]}},
            {"document_type": {"$in": ["incident_report"]}},
            {"created_date_int": {"$gte": 20260101}},
        ]
    }
    assert all(call["filter"] == expected for call in store.calls)


def test_single_filter_is_not_wrapped_and_empty_filters_are_none():
    assert SearchFilters(departments=["hr"]).to_pinecone() == {"department": {"$in": ["hr"]}}
    assert SearchFilters().to_pinecone() is None


def test_reference_ids_match_document_or_incident_family():
    assert SearchFilters(reference_ids=["INC-2026-014"]).to_pinecone() == {
        "$or": [{"doc_id": {"$in": ["INC-2026-014"]}}, {"doc_family": {"$in": ["INC-2026-014"]}}]
    }


def test_reference_ids_must_look_like_ids():
    with pytest.raises(ValidationError):
        SearchFilters(reference_ids=["x' OR 1=1"])


@pytest.mark.parametrize("query", ["", "   ", "x" * 1001])
async def test_invalid_query_is_rejected(query):
    with pytest.raises(InvalidRequestError):
        await make_retriever(FakeStore()).search(query, Role.VIEWER)


async def test_unknown_role_is_denied():
    with pytest.raises(AuthorizationError):
        await make_retriever(FakeStore()).search("payment", "guest")  # type: ignore[arg-type]


def test_filters_reject_unknown_department_and_reversed_dates():
    with pytest.raises(ValidationError):
        SearchFilters(departments=["marketing"])
    with pytest.raises(ValidationError):
        SearchFilters(date_from=date(2026, 5, 1), date_to=date(2026, 1, 1))
