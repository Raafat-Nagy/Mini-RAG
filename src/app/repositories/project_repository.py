from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only

from app.models.project import Project


class DuplicateProjectNameError(Exception):
    """Raised when an owner already has a project with the same name."""


class ProjectRepository:
    """Database queries and persistence operations for projects."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_for_owner(self, project_id: UUID, owner_id: UUID) -> Project | None:
        return await self.session.scalar(
            select(Project)
            .options(
                load_only(
                    Project.id,
                    Project.name,
                    Project.description,
                    Project.created_at,
                    Project.updated_at,
                )
            )
            .where(Project.id == project_id, Project.owner_user_id == owner_id)
        )

    async def get_by_id_for_owner_for_update(
        self, project_id: UUID, owner_id: UUID
    ) -> Project | None:
        return await self.session.scalar(
            select(Project)
            .options(load_only(Project.id))
            .where(Project.id == project_id, Project.owner_user_id == owner_id)
            .with_for_update()
        )

    async def get_by_id_for_owner(
        self, project_id: UUID, owner_id: UUID
    ) -> Project | None:
        return await self.session.scalar(
            select(Project)
            .options(load_only(Project.id))
            .where(Project.id == project_id, Project.owner_user_id == owner_id)
        )

    async def get_by_owner_and_name(self, owner_id: UUID, name: str) -> Project | None:
        return await self.session.scalar(
            select(Project)
            .options(load_only(Project.id))
            .where(
                Project.owner_user_id == owner_id,
                Project.name == name,
            )
        )

    async def list_for_owner(
        self, owner_id: UUID, limit: int, offset: int
    ) -> tuple[list[Project], int]:
        owner_filter = Project.owner_user_id == owner_id
        total = await self.session.scalar(
            select(func.count(Project.id)).where(owner_filter)
        )
        result = await self.session.scalars(
            select(Project)
            .options(
                load_only(
                    Project.id,
                    Project.name,
                    Project.description,
                    Project.created_at,
                    Project.updated_at,
                )
            )
            .where(owner_filter)
            .order_by(Project.created_at.desc(), Project.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.all()), total or 0

    async def create(self, project: Project) -> Project:
        self.session.add(project)
        try:
            await self.session.flush()
        except IntegrityError as exc:
            # The owner/name constraint also protects concurrent create requests.
            raise DuplicateProjectNameError from exc

        await self.session.refresh(project)
        return project

    async def delete(self, project: Project) -> None:
        await self.session.delete(project)
        await self.session.flush()

    async def update(self, project: Project) -> Project:
        try:
            await self.session.flush()
        except IntegrityError as exc:
            raise DuplicateProjectNameError from exc

        await self.session.refresh(project)
        return project
