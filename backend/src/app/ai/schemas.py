from pydantic import BaseModel, Field

MAX_CHAT_MESSAGE_LENGTH = 8000


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_CHAT_MESSAGE_LENGTH)
    system: str | None = None


class ChatUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class ChatData(BaseModel):
    model: str
    content: str
    usage: ChatUsage | None = None


MAX_EMBEDDING_TEXTS = 32


class EmbeddingRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_EMBEDDING_TEXTS)


class EmbeddingData(BaseModel):
    model: str
    dimension: int
    count: int
    vectors: list[list[float]]
