"""Application settings, loaded once from environment variables and the .env file.

Why pydantic-settings:
- Every setting has a type, so a wrong value (e.g. "abc" for a number) fails at startup,
  not halfway through a user's request.
- API keys are stored as SecretStr, so they print as "**********" in logs and errors.
- API keys are optional. The app still starts without them and reports what is missing
  on /health/ready, instead of crashing (graceful degradation).
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_JWT_SECRET_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,  # LLM_MODEL in .env fills the llm_model field
        extra="ignore",  # unknown variables in .env are ignored, not an error
    )

    # --- Application ---
    app_name: str = "Enterprise Knowledge Assistant"
    app_version: str = "0.1.0"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    # "console" is easy to read while developing; "json" is for log collectors in production.
    log_format: Literal["console", "json"] = "console"

    # --- LLM (Groq) ---
    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    llm_fallback_model: str = "openai/gpt-oss-20b"
    llm_api_key: SecretStr | None = None
    # Budget: (1 + retries) x timeout on the main model must leave time for the fallback model
    # inside CHAT_TIMEOUT_SECONDS (120). 2 x 30s = 60s, so the fallback still gets its turn.
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 1  # retries on the same model before switching to the fallback
    # Low temperature: answers about policies and incidents should be factual and repeatable.
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = 2048
    # gpt-oss models "think" before answering. "low" keeps answers fast and within the
    # free tier's token limits; raise it for harder analysis.
    llm_reasoning_effort: Literal["low", "medium", "high"] = "low"

    # --- Embeddings and vector database (Pinecone) ---
    embedding_model: str = "llama-text-embed-v2"
    embedding_dimension: int = 1024  # output size of llama-text-embed-v2
    pinecone_api_key: SecretStr | None = None
    pinecone_index_name: str = "enterprise-kb"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"  # the free Starter plan only offers this region

    # --- Retrieval ---
    documents_dir: str = "data/documents"
    bm25_params_path: str = "data/index/bm25_params.json"  # keyword statistics saved at ingestion
    # Weight of meaning-based (dense) search vs keyword (sparse) search, from 0 to 1.
    # 1.0 = meaning only, 0.0 = keywords only.
    hybrid_alpha: float = Field(default=0.6, ge=0.0, le=1.0)
    retrieval_top_k: int = Field(default=8, ge=1, le=50)
    # At most this many chunks from one document, so a single long document cannot fill
    # all the results and hide other relevant documents.
    retrieval_max_chunks_per_doc: int = Field(default=3, ge=1)
    retrieval_timeout_seconds: float = 15.0
    # Chunks scoring below this are treated as not relevant and are not shown to the LLM.
    # On the sample data relevant chunks score about 0.25-0.6 and unrelated ones below 0.15.
    retrieval_min_score: float = Field(default=0.18, ge=0.0, le=1.0)

    # --- Agents ---
    agent_max_search_queries: int = Field(default=3, ge=1, le=5)  # searches per question
    agent_max_sources: int = Field(default=8, ge=1, le=20)  # chunks given to the response agent
    agent_history_messages: int = Field(default=6, ge=0, le=20)  # earlier messages the agents see
    chat_timeout_seconds: float = 120.0  # a whole chat turn is stopped after this long
    chat_max_message_chars: int = 2000

    # --- Research agent (RLM, for questions that span many documents) ---
    # Sized for Groq's free tier (about 8,000 tokens per minute per model). See docs/rlm.md.
    research_max_documents: int = Field(default=12, ge=1, le=50)  # documents read per question
    research_catalog_limit: int = Field(default=80, ge=5, le=500)  # catalog lines the planner sees
    # A reading batch larger than this is split in half, recursively (about 1,500 tokens).
    research_batch_chars: int = Field(default=6000, ge=500)
    research_document_chars: int = Field(default=4000, ge=200)  # longer documents are cut
    # Notes longer than this are condensed (again recursively) before the answer is written.
    research_notes_chars: int = Field(default=6000, ge=500)
    research_max_depth: int = Field(default=3, ge=0, le=5)  # how deep splitting/condensing may go
    research_concurrency: int = Field(default=2, ge=1, le=8)  # reading calls at the same time
    research_timeout_seconds: float = 60.0  # leaves time for the answer within chat_timeout_seconds

    # --- Memory ---
    # "sqlite": conversations and long-term memory survive restarts (files in memory_dir).
    # "memory": kept in the process only, lost on restart (tests, quick experiments).
    memory_backend: Literal["sqlite", "memory"] = "sqlite"
    memory_dir: str = "data/memory"
    # Older messages beyond agent_history_messages are folded into a running summary once
    # this many of them have built up, so long conversations keep a small prompt.
    memory_summarize_after_messages: int = Field(default=8, ge=2, le=100)
    long_term_memory_max_items: int = Field(default=20, ge=0, le=200)  # per user; oldest dropped
    conversation_list_limit: int = Field(default=30, ge=1, le=200)
    chunk_max_chars: int = 1500

    # --- Observability (LangSmith) ---
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "enterprise-knowledge-assistant"

    # --- Auth (login tokens are JWTs signed with this secret) ---
    jwt_secret: SecretStr = SecretStr("change-me")
    jwt_algorithm: Literal["HS256"] = "HS256"
    jwt_issuer: str = "northwind-knowledge-assistant"
    jwt_expire_minutes: int = Field(default=60, ge=1, le=24 * 60)  # sign in again after this

    # --- Rate limiting (token bucket, per user) ---
    # A user can send up to CAPACITY messages in a burst; then one more every 1/REFILL seconds.
    rate_limit_capacity: int = Field(default=10, ge=1)
    rate_limit_refill_per_second: float = Field(default=0.5, gt=0)
    # Login attempts per client address: slows down password guessing.
    login_rate_limit_capacity: int = Field(default=5, ge=1)
    login_rate_limit_refill_per_second: float = Field(default=0.1, gt=0)  # one more try every 10 s

    # --- Tools (MCP server and analysis) ---
    mcp_timeout_seconds: float = 20.0  # one MCP call, including starting the server
    tool_max_calls: int = Field(default=3, ge=1, le=6)  # tool calls per question
    tool_max_rounds: int = Field(default=2, ge=1, le=4)  # choose-run-look rounds per question

    # --- Service URLs ---
    api_base_url: str = "http://localhost:8000"
    mcp_server_url: str = "http://localhost:8001"

    @model_validator(mode="after")
    def _require_strong_jwt_secret_in_production(self) -> "Settings":
        # Anyone who knows the secret can make a token for any user and role. The placeholder
        # is tolerated while developing (with a warning at startup), never in production.
        secret = self.jwt_secret.get_secret_value()
        if self.app_env == "production" and (secret == "change-me" or len(secret) < MIN_JWT_SECRET_LENGTH):
            raise ValueError(f"JWT_SECRET must be set to a random value of at least {MIN_JWT_SECRET_LENGTH} characters in production.")
        return self

    def missing_secrets(self) -> list[str]:
        """Names of required API keys that are not set. Used by the readiness check."""
        required = {
            "LLM_API_KEY": self.llm_api_key,
            "PINECONE_API_KEY": self.pinecone_api_key,
            "LANGSMITH_API_KEY": self.langsmith_api_key,
        }
        return [name for name, value in required.items() if not value]


@lru_cache
def get_settings() -> Settings:
    """Return the settings, reading .env only once (cached for the life of the process)."""
    return Settings()
