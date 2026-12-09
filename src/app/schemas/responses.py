from typing import Generic, Literal, TypeVar
from uuid import UUID

from pydantic import BaseModel, Field

T = TypeVar("T")

DEFAULT_PAGE_LIMIT = 20
MIN_PAGE_LIMIT = 1
MAX_PAGE_LIMIT = 100


class ApiError(BaseModel):
    code: str


class ApiResponse(BaseModel, Generic[T]):
    success: bool
    message: str
    data: T | None = None
    error: ApiError | None = None


class PaginatedData(BaseModel, Generic[T]):
    items: list[T]
    total: int = Field(ge=0)
    limit: int = Field(ge=MIN_PAGE_LIMIT, le=MAX_PAGE_LIMIT)
    offset: int = Field(ge=0)


class HealthData(BaseModel):
    status: str


class UploadData(BaseModel):
    document_id: UUID
    filename: str
    extension: str
    size_bytes: int


class ChunkPreview(BaseModel):
    chunk_index: int
    page: int | None = None
    start_index: int | None = None
    text_preview: str


class ProcessData(BaseModel):
    document_id: UUID
    filename: str
    extension: str
    status: Literal["processed", "failed", "skipped"]
    chunk_count: int
    chunks_preview: list[ChunkPreview]
    error_code: str | None = None
