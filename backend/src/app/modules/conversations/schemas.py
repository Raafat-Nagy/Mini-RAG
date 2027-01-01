from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.ai.schemas import ChatUsage
from app.modules.conversations.models import MAX_TITLE_LENGTH
from app.modules.rag.public import RagQuestion, SearchHitData


class ChatRequest(RagQuestion):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    # Send the same id when repeating a request, and the answer is saved once.
    id: UUID = Field(default_factory=uuid4)
    # The conversation to continue. Omitted means a new one.
    conversation_id: UUID | None = None


class ExchangeData(BaseModel):
    """A question, its answer, and the excerpts the answer is based on."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    question: str
    answer: str
    sources: list[SearchHitData]
    model: str
    usage: ChatUsage | None
    created_at: datetime


class TextEvent(BaseModel):
    """The next piece of the answer."""

    type: Literal["text"] = "text"
    text: str


class DoneEvent(BaseModel):
    """The whole answer, after it was saved."""

    type: Literal["done"] = "done"
    exchange: ExchangeData


class ErrorEvent(BaseModel):
    """The answer stopped, and nothing was saved."""

    type: Literal["error"] = "error"
    code: str
    message: str


ChatEvent = Annotated[TextEvent | DoneEvent | ErrorEvent, Field(discriminator="type")]


class ConversationUpdate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    title: str = Field(min_length=1, max_length=MAX_TITLE_LENGTH)


class ConversationData(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    project_id: UUID
    title: str
    created_at: datetime
    updated_at: datetime
