"""Project ownership checks for documents and RAG, in the caller's transaction."""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.projects.exceptions import ProjectNotFoundError
from app.modules.projects.repository import ProjectRepository

__all__ = ["ProjectAccess", "ProjectNotFoundError"]


class ProjectAccess:
    def __init__(self, session: AsyncSession) -> None:
        self._projects = ProjectRepository(session)

    async def get_owner_id(self, project_id: UUID) -> UUID:
        """Return the owner for background work that has no authenticated user."""
        owner_id = await self._projects.get_owner_id(project_id)
        if owner_id is None:
            raise ProjectNotFoundError()
        return owner_id

    async def require_owner(
        self, project_id: UUID, owner_id: UUID, *, for_update: bool = False
    ) -> None:
        """Hide other users' projects and optionally lock against concurrent deletion."""
        project = await self._projects.get_by_id_for_owner(
            project_id, owner_id, for_update=for_update
        )
        if project is None:
            raise ProjectNotFoundError()
