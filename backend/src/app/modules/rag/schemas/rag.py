from typing import Literal

from pydantic import BaseModel, Field

from app.ai.schemas import ChatUsage
from app.modules.rag.schemas.search import SearchHitData

MAX_RAG_MESSAGE_LENGTH = 2000
DEFAULT_RAG_SOURCES = 5
MIN_RAG_SOURCES = 1
MAX_RAG_SOURCES = 10


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class RagQuestion(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_RAG_MESSAGE_LENGTH)
    limit: int = Field(
        default=DEFAULT_RAG_SOURCES, ge=MIN_RAG_SOURCES, le=MAX_RAG_SOURCES
    )
    # Retrieval mode for the excerpts. Omitted means SEARCH_MODE.
    mode: Literal["dense", "hybrid"] | None = None


class RagRequest(RagQuestion):
    # Earlier messages of the conversation, oldest first.
    history: list[ChatTurn] = Field(default_factory=list)


class RagData(BaseModel):
    """An answer plus the excerpts it is based on."""

    model: str
    answer: str
    sources: list[SearchHitData] = Field(default_factory=list)
    usage: ChatUsage | None = None
