from pydantic import BaseModel, Field

MAX_EMBEDDING_TEXTS = 32


class EmbeddingRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_EMBEDDING_TEXTS)


class EmbeddingData(BaseModel):
    model: str
    dimension: int
    count: int
    vectors: list[list[float]]
