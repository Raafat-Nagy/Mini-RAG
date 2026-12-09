from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only

from app.models.chunk import Chunk
from app.models.document import Document
from app.models.processing_run import ProcessingRun
from app.models.project import Project


class ProcessingRepository:
    """Persistence operations for the current processing result and its chunks."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    def _run_columns(self):
        return load_only(
            ProcessingRun.id,
            ProcessingRun.document_id,
            ProcessingRun.status,
            ProcessingRun.chunk_size,
            ProcessingRun.chunk_overlap,
            ProcessingRun.source_hash,
            ProcessingRun.chunk_count,
        )

    async def get_current_run_for_document(
        self, document_id: UUID, owner_id: UUID
    ) -> ProcessingRun | None:
        return await self.session.scalar(
            select(ProcessingRun)
            .join(Document, Document.id == ProcessingRun.document_id)
            .join(Project, Project.id == Document.project_id)
            .options(self._run_columns())
            .where(
                ProcessingRun.document_id == document_id,
                ProcessingRun.status == "completed",
                Project.owner_user_id == owner_id,
            )
        )

    async def list_chunks_for_run(
        self, run_id: UUID, limit: int, offset: int
    ) -> tuple[list[Chunk], int]:
        total = await self.session.scalar(
            select(func.count(Chunk.id)).where(Chunk.processing_run_id == run_id)
        )
        result = await self.session.scalars(
            select(Chunk)
            .options(
                load_only(
                    Chunk.id,
                    Chunk.processing_run_id,
                    Chunk.chunk_index,
                    Chunk.content,
                    Chunk.metadata_,
                    Chunk.created_at,
                )
            )
            .where(Chunk.processing_run_id == run_id)
            .order_by(Chunk.chunk_index.asc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.all()), total or 0

    async def replace_current_result(
        self, document_id: UUID, run: ProcessingRun, chunks: list[Chunk]
    ) -> ProcessingRun:
        # The caller fully generates the new chunks before entering this replacement.
        # Insert and flush the new result first; the deferred unique constraint allows
        # the old and new runs to coexist only inside this transaction. If either the
        # insert or replacement fails, rollback restores the previous run and chunks.
        self.session.add(run)
        if chunks:
            self.session.add_all(chunks)
        await self.session.flush()
        await self.session.execute(
            delete(ProcessingRun)
            .where(
                ProcessingRun.document_id == document_id,
                ProcessingRun.id != run.id,
            )
            .execution_options(synchronize_session=False)
        )
        await self.session.flush()
        return run
