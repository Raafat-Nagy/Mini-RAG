from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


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


class ProjectProcessData(BaseModel):
    project_id: UUID
    total_documents: int
    processed_count: int
    skipped_count: int
    failed_count: int
    mode: Literal["pending", "all"]
    results: list[ProjectDocumentProcessItem]
