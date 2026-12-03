"""Search result models: what retrieval returns to agents, tools and the UI."""

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """One search hit, with everything needed to cite it and explain why it was found."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    document_type: str
    department: str
    access_level: str
    created_date: str
    source_path: str
    score: float = Field(description="Combined (hybrid) score used for ranking.")
    dense_score: float | None = Field(default=None, description="Meaning-based similarity, 0-1.")
    sparse_score: float | None = Field(default=None, description="Keyword (BM25) score, 0-1.")

    @property
    def citation(self) -> str:
        return f"[{self.doc_id}: {self.section}]"


class SearchResult(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    alpha: float = Field(description="Weight of dense vs keyword search used for this query.")
    keyword_weights: dict[str, float] = Field(default_factory=dict, description="BM25 weight of each query word.")
    namespaces_searched: list[str]
    failed_namespaces: list[str] = Field(default_factory=list)

    @property
    def is_partial(self) -> bool:
        """True when some namespaces failed, so results may be incomplete."""
        return bool(self.failed_namespaces)
