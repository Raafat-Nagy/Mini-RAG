from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.chat import ChatUsage
from app.schemas.search import SearchHitData

MAX_RAG_MESSAGE_LENGTH = 2000
DEFAULT_RAG_SOURCES = 5
MIN_RAG_SOURCES = 1
MAX_RAG_SOURCES = 10


class RagRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_RAG_MESSAGE_LENGTH)
    limit: int = Field(
        default=DEFAULT_RAG_SOURCES, ge=MIN_RAG_SOURCES, le=MAX_RAG_SOURCES
    )
    # Retrieval mode for the excerpts. Omitted means SEARCH_MODE.
    mode: Literal["dense", "hybrid"] | None = None


class RagData(BaseModel):
    """An answer plus the excerpts it was allowed to use."""

    model: str
    answer: str
    sources: list[SearchHitData] = Field(default_factory=list)
    usage: ChatUsage | None = None
