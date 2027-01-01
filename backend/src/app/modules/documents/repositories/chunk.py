"""Read committed chunks for embedding and for hydrating search results."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.documents.models.chunk import Chunk
from app.modules.documents.models.document import Document
from app.modules.documents.models.processing_run import ProcessingRun


class ChunkRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def list_for_project(
        self, *, project_id: UUID, owner_user_id: UUID
    ) -> list[tuple[UUID, UUID, str]]:
        """Return (chunk_id, project_id, content) for every chunk of a project."""
        stmt = (
            select(Chunk.id, Document.project_id, Chunk.content)
            .join(ProcessingRun, ProcessingRun.id == Chunk.processing_run_id)
            .join(Document, Document.id == ProcessingRun.document_id)
            .where(
                Document.project_id == project_id,
                Document.project.has(owner_user_id=owner_user_id),
            )
            .order_by(Chunk.chunk_index)
        )
        return [
            (chunk_id, pid, text)
            for chunk_id, pid, text in await self._session.execute(stmt)
        ]

    async def document_refs(
        self, project_id: UUID, owner_id: UUID, chunk_ids: list[UUID]
    ) -> dict[UUID, tuple[UUID, str, int | None]]:
        """Map chunk id -> (document id, filename, page number) for citations."""
        if not chunk_ids:
            return {}

        stmt = (
            select(
                Chunk.id,
                Document.id,
                Document.original_filename,
                # The PDF loader counts pages from zero; text files have none.
                Chunk.metadata_["page"].as_integer() + 1,
            )
            .join(ProcessingRun, ProcessingRun.id == Chunk.processing_run_id)
            .join(Document, Document.id == ProcessingRun.document_id)
            .where(
                Chunk.id.in_(chunk_ids),
                Document.project_id == project_id,
                Document.project.has(owner_user_id=owner_id),
            )
        )
        return {
            chunk_id: (document_id, filename, page)
            for chunk_id, document_id, filename, page in (
                await self._session.execute(stmt)
            ).all()
        }
