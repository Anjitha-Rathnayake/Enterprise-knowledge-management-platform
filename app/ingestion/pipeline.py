"""Ingestion pipeline: documents -> chunks -> dense + sparse vectors -> Pinecone.

Steps:
1. Load and validate every document (fails early if any metadata is wrong).
2. Split documents into section chunks.
3. Fit BM25 keyword statistics on all chunks and save them for query time.
4. Create the Pinecone index if needed. With reset=True, empty the namespaces first.
5. Embed all chunks (batched, concurrent).
6. Upsert each chunk into the namespace of its access level, with its metadata.

Re-running is safe: chunk IDs are stable ("<doc_id>#<n>"), so records are overwritten,
not duplicated. Use reset=True after deleting documents or shortening them, so that
chunks which no longer exist are removed too.
"""

import time
from collections import defaultdict
from typing import Any

from pydantic import BaseModel

from app.auth.rbac import AccessLevel
from app.core.config import Settings
from app.core.logging import get_logger
from app.ingestion.chunking import chunk_document
from app.ingestion.loaders import load_documents
from app.ingestion.models import Chunk
from app.retrieval.embeddings import PineconeEmbedder
from app.retrieval.filters import date_to_int
from app.retrieval.sparse import BM25Encoder
from app.retrieval.vector_store import PineconeVectorStore, create_pinecone_client

log = get_logger(__name__)


class IngestionReport(BaseModel):
    documents: int
    chunks: int
    chunks_per_namespace: dict[str, int]
    index_counts_after: dict[str, int]
    seconds: float


def chunk_record(chunk: Chunk, dense: list[float], encoder: BM25Encoder) -> dict[str, Any]:
    """One Pinecone record: ID, both vectors, and metadata for filtering and citations."""
    meta = chunk.metadata
    return {
        "id": chunk.id,
        "values": dense,
        "sparse_values": encoder.encode_document(chunk.search_text).to_pinecone(),
        "metadata": {
            "doc_id": meta.doc_id,
            "doc_family": meta.family_id,  # e.g. INC-2026-014 for its SUM, RCA and SEC reports
            "title": meta.title,
            "document_type": meta.document_type,
            "department": meta.department,
            "access_level": meta.access_level.value,
            "created_date": meta.created_date.isoformat(),
            "created_date_int": date_to_int(meta.created_date),
            "section": chunk.section,
            "chunk_index": chunk.chunk_index,
            "source_path": chunk.source_path,
            "text": chunk.text,
        },
    }


async def run_ingestion(settings: Settings, reset: bool = False) -> IngestionReport:
    started = time.perf_counter()

    documents = load_documents(settings.documents_dir)
    chunks = [chunk for doc in documents for chunk in chunk_document(doc, settings.chunk_max_chars)]
    log.info("documents_chunked", documents=len(documents), chunks=len(chunks))

    encoder = BM25Encoder().fit(chunk.search_text for chunk in chunks)
    encoder.save(settings.bm25_params_path)
    log.info("bm25_fitted", vocabulary=len(encoder.doc_freq), avg_chunk_tokens=round(encoder.avg_doc_length, 1))

    async with create_pinecone_client(settings) as client:
        store = PineconeVectorStore(client, settings)
        try:
            await store.ensure_index()
            if reset:
                for level in AccessLevel:
                    await store.delete_namespace(level.value)
                log.info("namespaces_cleared")

            embedder = PineconeEmbedder(client, settings.embedding_model)
            vectors = await embedder.embed_passages([chunk.search_text for chunk in chunks])

            by_namespace: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for chunk, dense in zip(chunks, vectors, strict=True):
                by_namespace[chunk.metadata.access_level.value].append(chunk_record(chunk, dense, encoder))

            for namespace, records in by_namespace.items():
                count = await store.upsert(namespace, records)
                log.info("namespace_upserted", namespace=namespace, records=count)

            index_counts = await store.namespace_counts()
        finally:
            await store.close()

    return IngestionReport(
        documents=len(documents),
        chunks=len(chunks),
        chunks_per_namespace={ns: len(records) for ns, records in sorted(by_namespace.items())},
        index_counts_after=index_counts,
        seconds=round(time.perf_counter() - started, 1),
    )
