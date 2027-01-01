from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

# Celery task that builds the vectors of a project.
EMBED_TASK = "rag.embed"


class EmbeddingBuildRequest(BaseModel):
    mode: Literal["pending", "all"] = Field(
        default="pending",
        description=(
            "'pending' embeds only chunks without a vector; 'all' embeds every "
            "chunk again, which is required after changing the embeddings model."
        ),
    )


class EmbeddingBuildData(BaseModel):
    project_id: UUID
    chunks: int = Field(description="Chunks embedded by this request.")
    skipped: int = Field(description="Chunks that already had a vector.")
