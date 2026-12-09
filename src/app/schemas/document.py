from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class DocumentData(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    project_id: UUID
    original_filename: str
    extension: str
    size_bytes: int
    status: str
    created_at: datetime
