"""BM25 keyword search, encoded as sparse vectors so Pinecone can search them.

Why keyword search next to embeddings: embeddings are good at meaning ("money transfer
problems" finds "fund transfer failures") but weak on exact terms such as incident IDs
("INC-2026-014"), product names or error codes. BM25 is good at exactly those.

How BM25 becomes a vector:
- Each word is mapped to a number (its "index") with a stable hash.
- A document's vector holds, for each of its words, how strongly that word represents the
  document (BM25 term frequency part, with saturation and length normalisation).
- A query's vector holds, for each of its words, how rare that word is in the collection
  (BM25 IDF part). Rare words like "gateway" count more than common words like "bank".
- The dot product of the two vectors is the BM25 score. Pinecone computes it for us.

Scaling: document weights are divided by (k1 + 1) so each is between 0 and 1, and query
weights are divided by their sum. So the keyword score stays between 0 and 1, on the same
scale as the embedding (cosine) score, which makes combining the two scores meaningful.

The collection statistics (document frequency of each word, average length) are learned at
ingestion time ("fit") and saved to JSON, so queries use the same numbers.
"""

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_TOKEN_PART_SEPARATOR = re.compile(r"[-_.]")
STOPWORDS = frozenset(
    "a an and are as at be been by can could did do does for from had has have how i if in into is it "
    "its me my of on or our over should so than that the their them then there these they this those "
    "to us was we were what when where which who why will with would you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words without stopwords. Joined terms such as document IDs are kept whole,
    as their leading prefixes, and as parts:
        "INC-2026-014-RCA" -> ["inc-2026", "inc-2026-014", "inc-2026-014-rca", "inc", "2026", "014", "rca"]
    so a search for "INC-2026-014" matches the summary, RCA and security annex of that incident."""
    tokens: list[str] = []
    for term in _TOKEN.findall(text.lower()):
        parts = [part for part in _TOKEN_PART_SEPARATOR.split(term) if part]
        if len(parts) > 1:
            tokens.extend("-".join(parts[:end]) for end in range(2, len(parts) + 1))
        tokens.extend(parts)
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def token_index(token: str) -> int:
    """Stable 32-bit number for a word. Python's hash() changes between runs, so it can't be used."""
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big")


class SparseVector(BaseModel):
    indices: list[int]
    values: list[float]

    @classmethod
    def from_weights(cls, weights: dict[str, float]) -> "SparseVector":
        merged: dict[int, float] = {}
        for token, weight in weights.items():
            index = token_index(token)
            merged[index] = merged.get(index, 0.0) + weight  # Pinecone needs unique indices
        return cls(indices=list(merged), values=list(merged.values()))

    def is_empty(self) -> bool:
        return not self.indices

    def scaled(self, factor: float) -> "SparseVector":
        return SparseVector(indices=self.indices, values=[value * factor for value in self.values])

    def dot(self, other: "SparseVector") -> float:
        lookup = dict(zip(other.indices, other.values, strict=True))
        return sum(value * lookup.get(index, 0.0) for index, value in zip(self.indices, self.values, strict=True))

    def to_pinecone(self) -> dict[str, list]:
        return {"indices": self.indices, "values": self.values}


class BM25Encoder:
    """BM25 with the standard parameters k1=1.2 (term saturation) and b=0.75 (length normalisation)."""

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freq: dict[str, int] = {}
        self.n_docs = 0
        self.avg_doc_length = 0.0

    @property
    def is_fitted(self) -> bool:
        return self.n_docs > 0

    def fit(self, texts: Iterable[str]) -> "BM25Encoder":
        """Learn collection statistics: how many chunks contain each word, and average length."""
        doc_freq: Counter[str] = Counter()
        total_length = 0
        n_docs = 0
        for text in texts:
            tokens = tokenize(text)
            doc_freq.update(set(tokens))
            total_length += len(tokens)
            n_docs += 1
        if n_docs == 0:
            raise ValueError("Cannot fit BM25 on an empty collection")
        self.doc_freq = dict(doc_freq)
        self.n_docs = n_docs
        self.avg_doc_length = total_length / n_docs
        return self

    def document_term_weights(self, text: str) -> dict[str, float]:
        self._require_fitted()
        tokens = tokenize(text)
        if not tokens:
            return {}
        length_norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_doc_length)
        return {
            token: (tf * (self.k1 + 1) / (tf + length_norm)) / (self.k1 + 1)
            for token, tf in Counter(tokens).items()
        }

    def query_term_weights(self, text: str) -> dict[str, float]:
        """Weight of each query word (sums to 1). Also shown in the UI to explain keyword matching."""
        self._require_fitted()
        known_tokens = {token for token in tokenize(text) if token in self.doc_freq}
        idf = {token: self._idf(token) for token in known_tokens}
        total = sum(idf.values())
        return {token: weight / total for token, weight in idf.items()} if total else {}

    def encode_document(self, text: str) -> SparseVector:
        return SparseVector.from_weights(self.document_term_weights(text))

    def encode_query(self, text: str) -> SparseVector:
        return SparseVector.from_weights(self.query_term_weights(text))

    def _idf(self, token: str) -> float:
        df = self.doc_freq.get(token, 0)
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("BM25Encoder must be fitted (or loaded) before encoding")

    # --- Persistence ---

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "k1": self.k1,
            "b": self.b,
            "n_docs": self.n_docs,
            "avg_doc_length": self.avg_doc_length,
            "doc_freq": dict(sorted(self.doc_freq.items())),
        }
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BM25Encoder":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        encoder = cls(k1=data["k1"], b=data["b"])
        encoder.n_docs = data["n_docs"]
        encoder.avg_doc_length = data["avg_doc_length"]
        encoder.doc_freq = data["doc_freq"]
        return encoder
