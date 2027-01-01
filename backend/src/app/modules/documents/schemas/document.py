from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class ProcessingRunData(BaseModel):
    """The settings and size of a document's last successful processing."""

    model_config = ConfigDict(from_attributes=True)

    chunk_size: int
    chunk_overlap: int
    chunk_count: int | None


class DocumentData(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    project_id: UUID
    original_filename: str
    extension: str
    size_bytes: int
    status: str
    created_at: datetime
    processing_run: ProcessingRunData | None = None


class UploadData(BaseModel):
    document_id: UUID
    filename: str
    extension: str
    size_bytes: int
