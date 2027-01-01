from collections.abc import Callable
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload, load_only

from app.db.session import register_transaction_callbacks
from app.modules.documents.models.chunk import Chunk
from app.modules.documents.models.document import Document
from app.modules.documents.models.processing_run import ProcessingRun


class DocumentRepository:
    """Database queries and persistence operations for documents."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, document: Document) -> Document:
        self.session.add(document)
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def get_by_id_for_owner(
        self, document_id: UUID, owner_id: UUID
    ) -> Document | None:
        return await self.session.scalar(
            select(Document)
            .options(
                load_only(
                    Document.id,
                    Document.project_id,
                    Document.original_filename,
                    Document.stored_filename,
                    Document.storage_key,
                    Document.extension,
                    Document.size_bytes,
                    Document.status,
                    Document.created_at,
                ),
                joinedload(Document.processing_run),
            )
            .where(
                Document.id == document_id,
                Document.project.has(owner_user_id=owner_id),
            )
        )

    async def list_all_for_project_for_owner(
        self, project_id: UUID, owner_id: UUID
    ) -> list[Document]:
        result = await self.session.scalars(
            select(Document)
            .options(
                load_only(
                    Document.id,
                    Document.project_id,
                    Document.stored_filename,
                    Document.storage_key,
                )
            )
            .where(
                Document.project_id == project_id,
                Document.project.has(owner_user_id=owner_id),
            )
            .order_by(Document.created_at.desc(), Document.id.desc())
        )
        return list(result.all())

    async def list_chunk_ids(self, document_id: UUID) -> list[UUID]:
        result = await self.session.scalars(
            select(Chunk.id)
            .join(ProcessingRun, ProcessingRun.id == Chunk.processing_run_id)
            .where(ProcessingRun.document_id == document_id)
        )
        return list(result.all())

    async def delete(self, document: Document) -> None:
        await self.session.delete(document)
        await self.session.flush()

    def defer_file_cleanup(
        self,
        *,
        after_commit: Callable[[], None] | None = None,
        after_rollback: Callable[[], None] | None = None,
    ) -> None:
        register_transaction_callbacks(
            self.session,
            after_commit=after_commit,
            after_rollback=after_rollback,
        )

    async def list_for_project(
        self,
        project_id: UUID,
        owner_id: UUID,
        limit: int,
        offset: int,
        document_ids: list[UUID] | None = None,
    ) -> tuple[list[Document], int]:
        project_filter = [
            Document.project_id == project_id,
            Document.project.has(owner_user_id=owner_id),
        ]
        if document_ids is not None:
            project_filter.append(Document.id.in_(document_ids))
        total = await self.session.scalar(
            select(func.count(Document.id)).where(*project_filter)
        )
        result = await self.session.scalars(
            select(Document)
            .options(
                load_only(
                    Document.id,
                    Document.project_id,
                    Document.original_filename,
                    Document.stored_filename,
                    Document.storage_key,
                    Document.extension,
                    Document.size_bytes,
                    Document.status,
                    Document.created_at,
                ),
                joinedload(Document.processing_run),
            )
            .where(*project_filter)
            .order_by(Document.created_at.desc(), Document.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.all()), total or 0

    async def mark_processed(self, document: Document) -> Document:
        document.status = "processed"
        await self.session.flush()
        return document

    async def mark_failed(self, document: Document) -> Document:
        document.status = "failed"
        await self.session.flush()
        return document
