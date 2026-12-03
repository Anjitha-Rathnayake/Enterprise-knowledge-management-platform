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

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    llm_timeout_seconds: float = 60.0

    # --- Embeddings and vector database (Pinecone) ---
    embedding_model: str = "llama-text-embed-v2"
    pinecone_api_key: SecretStr | None = None
    pinecone_index_name: str = "enterprise-kb"

    # --- Observability (LangSmith) ---
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "enterprise-knowledge-assistant"

    # --- Auth ---
    jwt_secret: SecretStr = SecretStr("change-me")

    # --- Rate limiting (token bucket, per user) ---
    rate_limit_capacity: int = 10
    rate_limit_refill_per_second: float = 0.5

    # --- Service URLs ---
    api_base_url: str = "http://localhost:8000"
    mcp_server_url: str = "http://localhost:8001"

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
