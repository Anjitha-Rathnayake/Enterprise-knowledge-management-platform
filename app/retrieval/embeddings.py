"""Dense embeddings ("meaning vectors") from Pinecone's hosted llama-text-embed-v2 model.

Why Pinecone-hosted embeddings: no extra provider or API key, the model runs next to the
index, and llama-text-embed-v2 is a strong, multilingual retrieval model on the free plan.

The model is told whether it is embedding a "passage" (a document chunk) or a "query"
(a user question). It encodes them slightly differently, which improves matching.
"""

import asyncio
from typing import Literal

from pinecone import PineconeAsyncio, PineconeError

from app.core.exceptions import VectorStoreError
from app.core.logging import get_logger

log = get_logger(__name__)

MAX_INPUTS_PER_REQUEST = 96  # Pinecone's limit per embed call for this model


class PineconeEmbedder:
    def __init__(self, client: PineconeAsyncio, model: str, timeout_seconds: float = 30.0):
        self._client = client
        self._model = model
        self._timeout = timeout_seconds

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], input_type="query"))[0]

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed many chunks, in batches of 96, with the batches sent concurrently."""
        batches = [texts[i : i + MAX_INPUTS_PER_REQUEST] for i in range(0, len(texts), MAX_INPUTS_PER_REQUEST)]
        results = await asyncio.gather(*(self._embed(batch, input_type="passage") for batch in batches))
        return [vector for batch in results for vector in batch]

    async def _embed(self, texts: list[str], input_type: Literal["query", "passage"]) -> list[list[float]]:
        try:
            async with asyncio.timeout(self._timeout):
                response = await self._client.inference.embed(
                    model=self._model,
                    inputs=texts,
                    parameters={"input_type": input_type, "truncate": "END"},
                )
        except (PineconeError, TimeoutError) as exc:
            log.error("embedding_failed", model=self._model, inputs=len(texts), error=repr(exc))
            raise VectorStoreError(details={"stage": "embedding", "error_type": type(exc).__name__}) from exc
        return [list(item.values) for item in response.data]
