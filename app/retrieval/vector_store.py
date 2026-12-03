"""Async wrapper around the Pinecone index.

Index design:
- One serverless index with metric "dotproduct". This is the metric Pinecone requires for
  hybrid search, where each record has a dense vector AND a sparse (keyword) vector.
  Because the embeddings are normalised, dot product equals cosine similarity.
- One namespace per access level: "internal", "confidential", "restricted".
  A query only goes to the namespaces the user's role allows, so restricted chunks are never
  even searched for a viewer. This is a stronger guarantee than a metadata filter alone,
  because a bug in a filter cannot leak data from a namespace that was never queried.
- Metadata on every record (department, document_type, created_date_int, ...) supports
  filtering, and doc_id / title / section / text support citations.

Failures are turned into VectorStoreError so callers handle one error type. The SDK retries
temporary errors (429, 5xx, timeouts) itself, configured in create_pinecone_client.
"""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

from pinecone import NotFoundError, PineconeAsyncio, PineconeError, RetryConfig, ServerlessSpec

from app.core.config import Settings
from app.core.exceptions import VectorStoreError
from app.core.logging import get_logger
from app.retrieval.sparse import SparseVector

log = get_logger(__name__)


def create_pinecone_client(settings: Settings) -> PineconeAsyncio:
    if settings.pinecone_api_key is None:
        raise VectorStoreError("Document search is not configured (PINECONE_API_KEY is missing).")
    return PineconeAsyncio(
        api_key=settings.pinecone_api_key.get_secret_value(),
        timeout=settings.retrieval_timeout_seconds,
        # Bounded retries: 2 retries, at most 4 s apart, so a slow outage fails fast.
        retry_config=RetryConfig(max_retries=2, backoff_factor=0.25, max_wait=4.0),
    )


class PineconeVectorStore:
    def __init__(self, client: PineconeAsyncio, settings: Settings):
        self._client = client
        self._settings = settings
        self._index: Any = None  # AsyncIndex, opened lazily by _get_index()

    async def ensure_index(self) -> None:
        """Create the hybrid-ready index if it does not exist yet (used by ingestion)."""
        name = self._settings.pinecone_index_name
        try:
            if await self._client.has_index(name):
                return
            log.info("creating_index", index=name, dimension=self._settings.embedding_dimension)
            await self._client.create_index(
                name=name,
                dimension=self._settings.embedding_dimension,
                metric="dotproduct",
                spec=ServerlessSpec(cloud=self._settings.pinecone_cloud, region=self._settings.pinecone_region),
            )
        except PineconeError as exc:
            raise VectorStoreError(details={"stage": "create_index", "error": repr(exc)}) from exc

    async def upsert(self, namespace: str, records: Sequence[Mapping[str, Any]]) -> int:
        index = await self._get_index()
        try:
            response = await index.upsert(vectors=records, namespace=namespace, batch_size=100, show_progress=False)
        except PineconeError as exc:
            raise VectorStoreError(details={"stage": "upsert", "namespace": namespace, "error": repr(exc)}) from exc
        return response.upserted_count

    async def delete_namespace(self, namespace: str) -> None:
        index = await self._get_index()
        try:
            await index.delete(delete_all=True, namespace=namespace)
        except NotFoundError:
            pass  # namespace does not exist yet: nothing to delete
        except PineconeError as exc:
            raise VectorStoreError(details={"stage": "delete", "namespace": namespace, "error": repr(exc)}) from exc

    async def query(
        self,
        namespace: str,
        dense: list[float],
        sparse: SparseVector | None,
        top_k: int,
        metadata_filter: dict[str, Any] | None,
    ) -> list[Any]:
        """Hybrid query in one namespace. Returns matches with metadata and vector values."""
        index = await self._get_index()
        try:
            async with asyncio.timeout(self._settings.retrieval_timeout_seconds):
                response = await index.query(
                    namespace=namespace,
                    vector=dense,
                    sparse_vector=sparse.to_pinecone() if sparse and not sparse.is_empty() else None,
                    top_k=top_k,
                    filter=metadata_filter,
                    include_metadata=True,
                    include_values=True,  # lets us report the dense and keyword score separately
                )
        except (PineconeError, TimeoutError) as exc:
            raise VectorStoreError(
                details={"stage": "query", "namespace": namespace, "error_type": type(exc).__name__}
            ) from exc
        return list(response.matches)

    async def namespace_counts(self) -> dict[str, int]:
        index = await self._get_index()
        stats = await index.describe_index_stats()
        return {name: summary.vector_count for name, summary in (stats.namespaces or {}).items()}

    async def close(self) -> None:
        if self._index is not None:
            await self._index.close()
            self._index = None

    async def _get_index(self) -> Any:
        if self._index is None:
            try:
                description = await self._client.describe_index(self._settings.pinecone_index_name)
            except NotFoundError as exc:
                raise VectorStoreError(
                    "The document index does not exist yet. Run the ingestion script first.",
                    details={"index": self._settings.pinecone_index_name},
                ) from exc
            except PineconeError as exc:
                raise VectorStoreError(details={"stage": "describe_index", "error": repr(exc)}) from exc
            self._index = self._client.IndexAsyncio(host=description.host)
        return self._index
