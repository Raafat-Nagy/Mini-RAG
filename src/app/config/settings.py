from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Mini-RAG API"
    app_version: str = "0.1.0"
    debug: bool = False
    app_host: str = "0.0.0.0"
    app_port: int = Field(default=8000, ge=1, le=65535)
    api_v1_prefix: str = "/api/v1"
    max_upload_size: int = Field(default=10 * 1024 * 1024, gt=0)
    upload_chunk_size: int = Field(default=64 * 1024, gt=0)
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    upload_dir: Path = Path("./uploads")
    database_url: str | None = None
    jwt_secret_key: SecretStr | None = None
    jwt_access_token_expire_minutes: int = Field(default=30, gt=0, le=1440)

    # Vector store backend: pgvector keeps vectors beside the chunks, qdrant
    # keeps them in a separate service.
    vector_store_backend: Literal["pgvector", "qdrant"] = "pgvector"
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "chunk_embeddings"

    # Retrieval defaults: the mode a search uses when the request omits it, the
    # balance between the dense and the lexical half of a hybrid query, and how
    # many candidates each half contributes before fusion.
    search_mode: Literal["dense", "hybrid"] = "dense"
    hybrid_dense_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    hybrid_candidates: int = Field(default=20, gt=0)

    chat_model: str | None = None
    chat_model_provider: str | None = None
    chat_model_base_url: str | None = None
    chat_model_api_key: SecretStr | None = None
    chat_model_temperature: float = Field(default=0.0, ge=0)

    embeddings_model: str | None = None
    embeddings_provider: str | None = None
    embeddings_base_url: str | None = None
    embeddings_api_key: SecretStr | None = None
    embeddings_dimension: int | None = Field(default=None, gt=0)
    embeddings_check_ctx_length: bool = False

    @field_validator("qdrant_api_key", mode="before")
    @classmethod
    def blank_qdrant_api_key_is_none(cls, value: object) -> object:
        """An empty QDRANT_API_KEY means the server runs without a token."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("jwt_secret_key")
    @classmethod
    def validate_jwt_secret_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value()) < 32:
            raise ValueError("JWT_SECRET_KEY must contain at least 32 characters")
        return value

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
