"""Read committed chunks for embedding and for hydrating search results."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chunk import Chunk
from app.models.document import Document
from app.models.processing_run import ProcessingRun
from app.models.project import Project


class ChunkRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def list_for_project(
        self, *, project_id: UUID, owner_user_id: UUID
    ) -> list[tuple[UUID, UUID, str]]:
        """Return (chunk_id, project_id, content) for every chunk of a project."""
        stmt = (
            select(Chunk.id, Project.id, Chunk.content)
            .join(ProcessingRun, ProcessingRun.id == Chunk.processing_run_id)
            .join(Document, Document.id == ProcessingRun.document_id)
            .join(Project, Project.id == Document.project_id)
            .where(Project.id == project_id, Project.owner_user_id == owner_user_id)
            .order_by(Chunk.chunk_index)
        )
        return list((await self._session.execute(stmt)).all())

    async def document_refs(
        self, chunk_ids: list[UUID]
    ) -> dict[UUID, tuple[UUID, str]]:
        """Map chunk id -> (document id, original filename) for citations."""
        if not chunk_ids:
            return {}

        stmt = (
            select(Chunk.id, Document.id, Document.original_filename)
            .join(ProcessingRun, ProcessingRun.id == Chunk.processing_run_id)
            .join(Document, Document.id == ProcessingRun.document_id)
            .where(Chunk.id.in_(chunk_ids))
        )
        return {
            chunk_id: (document_id, filename)
            for chunk_id, document_id, filename in (
                await self._session.execute(stmt)
            ).all()
        }
