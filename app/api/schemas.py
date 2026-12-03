"""Pydantic request and response models for the API.

Request models validate user input before any agent runs (input validation): length limits,
allowed characters for IDs, and no unknown fields. Response models document the API
(they appear in /docs) and guarantee the shape of what the server returns.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"


class HealthResponse(BaseModel):
    """Liveness: the API process is running."""

    status: Literal["ok"] = "ok"
    app: str
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    """Readiness: whether the API has what it needs to serve chat requests."""

    status: Literal["ready", "degraded"]
    checks: dict[str, bool] = Field(description="Each dependency and whether it is available.")
    missing_configuration: list[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown fields are rejected, not ignored

    message: str = Field(min_length=1, max_length=2000, description="The user's question.")
    session_id: str | None = Field(
        default=None,
        pattern=SESSION_ID_PATTERN,
        description="Continue this conversation. Leave empty to start a new one.",
    )

    @field_validator("message")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class CitationOut(BaseModel):
    doc_id: str
    section: str
    title: str | None = None
    verified: bool


class SourceOut(BaseModel):
    citation: str
    doc_id: str
    title: str
    section: str
    document_type: str
    access_level: str
    created_date: str
    score: float
    dense_score: float | None = None
    keyword_score: float | None = None
    text: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    intent: str | None = None
    citations: list[CitationOut] = Field(default_factory=list)
    sources: list[SourceOut] = Field(default_factory=list)
    retrieval: dict | None = None
    research: dict | None = None  # research questions only: documents planned, read and failed


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    citations: list[CitationOut] = Field(default_factory=list)


class ConversationSummary(BaseModel):
    session_id: str
    title: str = Field(description="The first question, shortened")
    created_at: str
    updated_at: str
    turns: int


class SessionHistory(BaseModel):
    session_id: str
    messages: list[HistoryMessage]


class UserOut(BaseModel):
    user_id: str
    display_name: str
    role: str
    department: str
    access_levels: list[str] = Field(description="Document sensitivity levels this user may search")
    allowed_tools: list[str] = Field(description="Tools the agents may use on this user's behalf")


# --- Login ---


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    # Length limit: a huge "password" would make the deliberately slow hash even slower.
    password: str = Field(min_length=1, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int = Field(description="Seconds until the token expires")
    user: UserOut


# --- Administration ---


class RolePermissions(BaseModel):
    role: str
    access_levels: list[str]
    tools: list[str]


class PermissionsOut(BaseModel):
    roles: list[RolePermissions]
    rate_limit: dict[str, float]


# --- Long-term memory ---


class MemoryOut(BaseModel):
    memory_id: str
    text: str
    created_at: str


class DeletedCount(BaseModel):
    deleted: int
