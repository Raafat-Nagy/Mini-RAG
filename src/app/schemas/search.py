from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

DEFAULT_SEARCH_LIMIT = 10
MIN_SEARCH_LIMIT = 1
MAX_SEARCH_LIMIT = 50


class EmbeddingBuildData(BaseModel):
    project_id: UUID
    chunks: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(
        default=DEFAULT_SEARCH_LIMIT, ge=MIN_SEARCH_LIMIT, le=MAX_SEARCH_LIMIT
    )
    # "hybrid" adds a lexical pass and fuses both rankings; "dense" is the
    # cosine-only search every backend supports. Omitted means the SEARCH_MODE
    # default from the environment.
    mode: Literal["dense", "hybrid"] | None = None


class SearchHitData(BaseModel):
    chunk_id: UUID
    document_id: UUID
    filename: str
    score: float
    content: str


class SearchData(BaseModel):
    query: str
    count: int
    hits: list[SearchHitData]
