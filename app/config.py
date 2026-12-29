"""Application settings loaded from environment variables (see .env.example)."""

from datetime import date
from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration.

    There is deliberately no setting for LLM credentials: the provider, model, and API key
    arrive with each request as headers (Requirement 13).
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://pitch:pitch_local@localhost:5432/pitch"
    redis_url: str = "redis://localhost:6379/0"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, gt=0)
    fastembed_cache_path: str | None = None
    embedding_cache_ttl_seconds: int = Field(default=604_800, ge=0)
    retrieval_top_k: int = Field(default=6, ge=1, le=20)
    chunk_max_chars: int = Field(default=1000, ge=200)
    chunk_overlap_chars: int = Field(default=150, ge=0)
    max_compliance_retries: int = Field(default=2, ge=0, le=5)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    azure_openai_default_api_version: str = "2024-10-21"
    eligibility_as_of: date | None = None
    seed_data_dir: str = "data"
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if self.chunk_overlap_chars >= self.chunk_max_chars:
            raise ValueError("CHUNK_OVERLAP_CHARS must be smaller than CHUNK_MAX_CHARS")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, read once from the environment."""
    return Settings()
