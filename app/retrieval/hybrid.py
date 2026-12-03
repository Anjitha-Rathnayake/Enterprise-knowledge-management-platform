"""Hybrid search: meaning-based (dense) + keyword (sparse BM25) in one ranked list.

How a search works:
1. Access: the user's role decides which namespaces (access levels) are searched.
2. Encode the question twice: a dense embedding and a BM25 sparse vector.
3. Weight them with alpha:  dense * alpha  and  sparse * (1 - alpha).
   Pinecone's dot product then returns
       score = alpha * dense_similarity + (1 - alpha) * keyword_score
   which is the "hybrid ranking" combining both scores in one step.
4. Query all allowed namespaces at the same time (asyncio.gather) and merge by score.
   Each namespace returns extra candidates; then at most max_chunks_per_doc chunks per
   document are kept, so one document cannot fill every slot (result diversity).
5. For transparency, recompute each part of the score from the returned vectors, so the UI
   and traces can show WHY a chunk ranked where it did.

Graceful degradation: if one namespace fails, the others' results are still returned and
marked partial. Only if every namespace fails is a VectorStoreError raised.
"""

import asyncio
from typing import Any, Protocol

from langsmith import traceable
from pinecone import PineconeAsyncio

from app.auth.rbac import Role, allowed_access_levels
from app.core.config import Settings
from app.core.exceptions import AuthorizationError, InvalidRequestError, VectorStoreError
from app.core.logging import get_logger
from app.retrieval.embeddings import PineconeEmbedder
from app.retrieval.filters import SearchFilters
from app.retrieval.models import RetrievedChunk, SearchResult
from app.retrieval.sparse import BM25Encoder, SparseVector
from app.retrieval.vector_store import PineconeVectorStore

log = get_logger(__name__)

MAX_QUERY_CHARS = 1000


class QueryEmbedder(Protocol):
    async def embed_query(self, text: str) -> list[float]: ...


class VectorSearch(Protocol):
    async def query(
        self,
        namespace: str,
        dense: list[float],
        sparse: SparseVector | None,
        top_k: int,
        metadata_filter: dict[str, Any] | None,
    ) -> list[Any]: ...


class HybridRetriever:
    def __init__(
        self,
        store: VectorSearch,
        embedder: QueryEmbedder,
        sparse_encoder: BM25Encoder,
        alpha: float = 0.6,
        top_k: int = 8,
        max_chunks_per_doc: int = 3,
    ):
        self._store = store
        self._embedder = embedder
        self._sparse = sparse_encoder
        self._alpha = alpha
        self._top_k = top_k
        self._max_chunks_per_doc = max_chunks_per_doc

    @traceable(
        run_type="retriever",
        name="hybrid_search",
        process_inputs=lambda inputs: _trace_inputs(inputs),
        process_outputs=lambda output: _trace_outputs(output),
    )
    async def search(
        self,
        query: str,
        role: Role,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
    ) -> SearchResult:
        query = query.strip()
        if not query or len(query) > MAX_QUERY_CHARS:
            raise InvalidRequestError(f"Search text must be 1-{MAX_QUERY_CHARS} characters.")

        namespaces = [level.value for level in allowed_access_levels(role)]
        if not namespaces:
            raise AuthorizationError()
        top_k = top_k or self._top_k
        metadata_filter = filters.to_pinecone() if filters else None

        # 2. Encode the question both ways. Keyword encoding is local and instant.
        dense = await self._embedder.embed_query(query)
        keyword_weights = self._sparse.query_term_weights(query)
        sparse = SparseVector.from_weights(keyword_weights)
        # If no query word is in the collection, rank by meaning only.
        alpha = self._alpha if not sparse.is_empty() else 1.0

        # 3 + 4. Weighted vectors, all allowed namespaces queried concurrently.
        weighted_dense = [value * alpha for value in dense]
        weighted_sparse = sparse.scaled(1 - alpha) if not sparse.is_empty() else None
        candidates_per_namespace = top_k * 3  # extra candidates to fill slots after the diversity cap
        outcomes = await asyncio.gather(
            *(
                self._store.query(ns, weighted_dense, weighted_sparse, candidates_per_namespace, metadata_filter)
                for ns in namespaces
            ),
            return_exceptions=True,
        )

        chunks: list[RetrievedChunk] = []
        failed: list[str] = []
        for namespace, outcome in zip(namespaces, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                failed.append(namespace)
                log.warning("namespace_search_failed", namespace=namespace, error=repr(outcome))
                continue
            chunks.extend(_to_chunk(match, dense, sparse) for match in outcome)

        if failed and len(failed) == len(namespaces):
            raise VectorStoreError(details={"stage": "search", "failed_namespaces": failed})

        chunks.sort(key=lambda chunk: chunk.score, reverse=True)
        result = SearchResult(
            query=query,
            chunks=limit_per_document(chunks, self._max_chunks_per_doc)[:top_k],
            alpha=alpha,
            keyword_weights=keyword_weights,
            namespaces_searched=namespaces,
            failed_namespaces=failed,
        )
        log.info(
            "search_completed",
            role=role.value,
            namespaces=namespaces,
            filters=metadata_filter,
            results=len(result.chunks),
            top_doc=result.chunks[0].doc_id if result.chunks else None,
            partial=result.is_partial,
        )
        return result


def _trace_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """What LangSmith shows as this search's input (without the retriever object itself)."""
    filters = inputs.get("filters")
    return {
        "query": inputs.get("query"),
        "role": str(inputs.get("role")),
        "filters": filters.model_dump(exclude_none=True, mode="json") if filters else None,
        "top_k": inputs.get("top_k"),
    }


def _trace_outputs(output: Any) -> dict[str, Any]:
    """Results in LangSmith's retriever format, so the trace shows each document and its scores."""
    if not isinstance(output, SearchResult):
        return {"output": output}
    return {
        "documents": [
            {
                "type": "Document",
                "page_content": chunk.text,
                "metadata": {
                    "citation": chunk.citation,
                    "title": chunk.title,
                    "access_level": chunk.access_level,
                    "score": round(chunk.score, 4),
                    "dense_score": round(chunk.dense_score, 4) if chunk.dense_score is not None else None,
                    "keyword_score": round(chunk.sparse_score, 4) if chunk.sparse_score is not None else None,
                },
            }
            for chunk in output.chunks
        ],
        "alpha": output.alpha,
        "keyword_weights": output.keyword_weights,
        "namespaces_searched": output.namespaces_searched,
        "failed_namespaces": output.failed_namespaces,
    }


def limit_per_document(chunks: list[RetrievedChunk], max_per_doc: int) -> list[RetrievedChunk]:
    """Keep the best max_per_doc chunks of each document, preserving the ranking order."""
    kept_per_doc: dict[str, int] = {}
    kept: list[RetrievedChunk] = []
    for chunk in chunks:
        if kept_per_doc.get(chunk.doc_id, 0) < max_per_doc:
            kept_per_doc[chunk.doc_id] = kept_per_doc.get(chunk.doc_id, 0) + 1
            kept.append(chunk)
    return kept


def _to_chunk(match: Any, query_dense: list[float], query_sparse: SparseVector) -> RetrievedChunk:
    """Build a RetrievedChunk from a Pinecone match, with the score split into its two parts."""
    metadata = match.metadata or {}
    dense_score = sparse_score = None
    if match.values:
        dense_score = sum(q * d for q, d in zip(query_dense, match.values, strict=False))
    if match.sparse_values and not query_sparse.is_empty():
        stored = SparseVector(indices=list(match.sparse_values.indices), values=list(match.sparse_values.values))
        sparse_score = query_sparse.dot(stored)

    return RetrievedChunk(
        chunk_id=match.id,
        doc_id=metadata.get("doc_id", ""),
        title=metadata.get("title", ""),
        section=metadata.get("section", ""),
        text=metadata.get("text", ""),
        document_type=metadata.get("document_type", ""),
        department=metadata.get("department", ""),
        access_level=metadata.get("access_level", ""),
        created_date=metadata.get("created_date", ""),
        source_path=metadata.get("source_path", ""),
        score=match.score,
        dense_score=dense_score,
        sparse_score=sparse_score,
    )


def build_hybrid_retriever(settings: Settings, client: PineconeAsyncio) -> HybridRetriever:
    """Wire up the retriever from settings. The BM25 statistics come from the last ingestion."""
    try:
        sparse_encoder = BM25Encoder.load(settings.bm25_params_path)
    except FileNotFoundError as exc:
        raise VectorStoreError(
            "Keyword search data is missing. Run the ingestion script first.",
            details={"path": settings.bm25_params_path},
        ) from exc
    return HybridRetriever(
        store=PineconeVectorStore(client, settings),
        embedder=PineconeEmbedder(client, settings.embedding_model, settings.retrieval_timeout_seconds),
        sparse_encoder=sparse_encoder,
        alpha=settings.hybrid_alpha,
        top_k=settings.retrieval_top_k,
        max_chunks_per_doc=settings.retrieval_max_chunks_per_doc,
    )
