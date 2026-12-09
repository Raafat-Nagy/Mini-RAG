from collections.abc import Callable
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only

from app.db.session import register_transaction_callbacks
from app.models.document import Document
from app.models.project import Project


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
            .join(Project, Project.id == Document.project_id)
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
                )
            )
            .where(
                Document.id == document_id,
                Project.owner_user_id == owner_id,
            )
        )

    async def list_all_for_project_for_owner(
        self, project_id: UUID, owner_id: UUID
    ) -> list[Document]:
        result = await self.session.scalars(
            select(Document)
            .join(Project, Project.id == Document.project_id)
            .options(
                load_only(
                    Document.id,
                    Document.project_id,
                    Document.stored_filename,
                    Document.storage_key,
                )
            )
            .where(
                Project.id == project_id,
                Project.owner_user_id == owner_id,
            )
            .order_by(Document.created_at.desc(), Document.id.desc())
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
    ) -> tuple[list[Document], int]:
        project_filter = (
            Project.id == project_id,
            Project.owner_user_id == owner_id,
        )
        total = await self.session.scalar(
            select(func.count(Document.id))
            .join(Project, Project.id == Document.project_id)
            .where(*project_filter)
        )
        result = await self.session.scalars(
            select(Document)
            .join(Project, Project.id == Document.project_id)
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
                )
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
