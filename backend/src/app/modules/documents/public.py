"""Read excerpts, describe processing jobs and stage cleanup, without ORM instances."""

from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.documents.repositories.chunk import ChunkRepository
from app.modules.documents.repositories.document import DocumentRepository
from app.modules.documents.schemas.processing import (
    PROCESS_TASK,
    PROCESSING_REQUEST_EXAMPLES,
    ProjectProcessingRequest,
)
from app.modules.documents.services.processing import resolve_chunk_config
from app.modules.documents.services.storage import stage_project_files_for_deletion

__all__ = [
    "PROCESSING_REQUEST_EXAMPLES",
    "PROCESS_TASK",
    "DocumentChunks",
    "ProjectProcessingRequest",
    "project_file_cleanup",
    "resolve_chunk_config",
]


class DocumentChunks:
    def __init__(self, session: AsyncSession) -> None:
        self._chunks = ChunkRepository(session)

    async def for_indexing(
        self, project_id: UUID, owner_id: UUID
    ) -> list[tuple[UUID, UUID, str]]:
        """Return (chunk id, project id, text) for the current processing results."""
        return await self._chunks.list_for_project(
            project_id=project_id, owner_user_id=owner_id
        )

    async def references(
        self, project_id: UUID, owner_id: UUID, chunk_ids: list[UUID]
    ) -> dict[UUID, tuple[UUID, str, int | None]]:
        """Return the document id, filename and page number of each matching chunk."""
        return await self._chunks.document_refs(project_id, owner_id, chunk_ids)


def project_file_cleanup(
    session: AsyncSession, upload_dir: Path
) -> Callable[[UUID, UUID], Awaitable[None]]:
    """Bind file staging to the transaction that will delete the project."""
    return partial(
        stage_project_files_for_deletion, DocumentRepository(session), upload_dir
    )
