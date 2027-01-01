from collections.abc import Awaitable, Callable
from uuid import UUID

from app.modules.projects.exceptions import (
    ProjectAlreadyExistsError,
    ProjectNotFoundError,
)
from app.modules.projects.models import Project
from app.modules.projects.repository import (
    DuplicateProjectNameError,
    ProjectRepository,
)
from app.modules.projects.schemas import ProjectCreate, ProjectData, ProjectUpdate
from app.pagination import DEFAULT_PAGE_LIMIT, PaginatedData


class ProjectService:
    """Manage projects without depending on document or vector storage."""

    def __init__(
        self,
        projects: ProjectRepository,
        *,
        stage_files: Callable[[UUID, UUID], Awaitable[None]],
        delete_vectors: Callable[[UUID], None],
    ) -> None:
        self.projects = projects
        self._stage_files = stage_files
        self._delete_vectors = delete_vectors

    async def create(self, payload: ProjectCreate, owner_id: UUID) -> ProjectData:
        if await self.projects.get_by_owner_and_name(owner_id, payload.name):
            raise ProjectAlreadyExistsError()

        project = Project(
            owner_user_id=owner_id,
            name=payload.name,
            description=payload.description,
        )
        try:
            created_project = await self.projects.create(project)
            return ProjectData.model_validate(created_project)
        except DuplicateProjectNameError as exc:
            # Handles a duplicate created concurrently after the pre-check.
            raise ProjectAlreadyExistsError() from exc

    async def get_for_owner(self, project_id: UUID, owner_id: UUID) -> ProjectData:
        project = await self.projects.get_for_owner(project_id, owner_id)
        if project is None:
            raise ProjectNotFoundError()
        return ProjectData.model_validate(project)

    async def update(
        self, project_id: UUID, owner_id: UUID, payload: ProjectUpdate
    ) -> ProjectData:
        project = await self.projects.get_for_owner(project_id, owner_id)
        if project is None:
            raise ProjectNotFoundError()

        changes = payload.model_dump(exclude_unset=True)
        new_name = changes.get("name")
        if new_name is not None and new_name != project.name:
            if await self.projects.get_by_owner_and_name(owner_id, new_name):
                raise ProjectAlreadyExistsError()
            project.name = new_name
        if "description" in changes:
            project.description = changes["description"]

        try:
            project = await self.projects.update(project)
        except DuplicateProjectNameError as exc:
            raise ProjectAlreadyExistsError() from exc
        return ProjectData.model_validate(project)

    async def delete(self, project_id: UUID, owner_id: UUID) -> None:
        project = await self.projects.get_by_id_for_owner(
            project_id, owner_id, for_update=True
        )
        if project is None:
            raise ProjectNotFoundError()

        # The lock also protects uploads; register file cleanup before the cascade.
        await self._stage_files(project_id, owner_id)
        self._delete_vectors(project_id)
        await self.projects.delete(project)

    async def list_for_owner(
        self,
        owner_id: UUID,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> PaginatedData[ProjectData]:
        projects, total = await self.projects.list_for_owner(owner_id, limit, offset)
        return PaginatedData[ProjectData](
            items=[ProjectData.model_validate(project) for project in projects],
            total=total,
            limit=limit,
            offset=offset,
        )
