from datetime import datetime
from typing import Literal
from uuid import UUID

from fastapi.openapi.models import Example
from pydantic import BaseModel, ConfigDict, Field

# Celery task that processes the documents of a project, or one of them.
PROCESS_TASK = "documents.process"


class ChunkData(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    chunk_index: int
    content: str
    metadata: dict[str, object] = Field(validation_alias="metadata_")
    created_at: datetime


class ProjectDocumentProcessItem(BaseModel):
    document_id: UUID
    status: Literal["processed", "failed", "skipped"]
    chunk_count: int = 0
    error_code: str | None = None


class ProcessingRequest(BaseModel):
    mode: Literal["pending", "all"] = "pending"
    chunk_size: int | None = Field(
        default=None,
        gt=0,
        description="Optional chunk size; defaults to the application setting.",
    )
    chunk_overlap: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Optional chunk overlap; defaults to the application setting and must "
            "be smaller than the effective chunk size."
        ),
    )


class ProjectProcessingRequest(ProcessingRequest):
    document_ids: list[UUID] | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description=(
            "Process only these documents of the project; every document when omitted."
        ),
    )


class ProcessingDefaults(BaseModel):
    """The chunk settings used when a request does not name them."""

    chunk_size: int
    chunk_overlap: int


PROCESSING_REQUEST_EXAMPLES: dict[str, Example] = {
    "pending_with_chunk_settings": {
        "summary": "Pending processing with explicit chunk settings",
        "value": {"mode": "pending", "chunk_size": 1000, "chunk_overlap": 200},
    }
}


class ProjectProcessData(BaseModel):
    project_id: UUID
    total_documents: int
    processed_count: int
    skipped_count: int
    failed_count: int
    mode: Literal["pending", "all"]
    results: list[ProjectDocumentProcessItem]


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
