from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, status

from app.api.deps import (
    CurrentUserDep,
    DocumentIngestionServiceDep,
    ProjectServiceDep,
)
from app.schemas.document import DocumentData
from app.schemas.project import ProjectCreate, ProjectData, ProjectUpdate
from app.schemas.responses import (
    DEFAULT_PAGE_LIMIT,
    MAX_PAGE_LIMIT,
    MIN_PAGE_LIMIT,
    ApiResponse,
    PaginatedData,
)

router = APIRouter()


@router.post(
    "",
    response_model=ApiResponse[ProjectData],
    status_code=status.HTTP_201_CREATED,
    summary="Create a project",
    description="Creates a project owned by the authenticated user. Names must be unique per user.",
)
async def create_project(
    payload: ProjectCreate,
    user: CurrentUserDep,
    service: ProjectServiceDep,
) -> ApiResponse[ProjectData]:
    project = await service.create(payload, owner_id=user.id)
    return ApiResponse(
        success=True,
        message="Project created successfully.",
        data=project,
    )


@router.get(
    "",
    response_model=ApiResponse[PaginatedData[ProjectData]],
    summary="List projects",
    description="Lists only the authenticated user's projects. Supports limit and offset pagination.",
)
async def list_projects(
    user: CurrentUserDep,
    service: ProjectServiceDep,
    limit: Annotated[
        int, Query(ge=MIN_PAGE_LIMIT, le=MAX_PAGE_LIMIT)
    ] = DEFAULT_PAGE_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ApiResponse[PaginatedData[ProjectData]]:
    page = await service.list_for_owner(user.id, limit=limit, offset=offset)
    return ApiResponse(
        success=True,
        message="Projects retrieved successfully.",
        data=page,
    )


@router.get(
    "/{project_id}",
    response_model=ApiResponse[ProjectData],
    summary="Get a project",
    description="Returns the project only to its owner; other users receive 404.",
)
async def get_project(
    project_id: UUID,
    user: CurrentUserDep,
    service: ProjectServiceDep,
) -> ApiResponse[ProjectData]:
    project = await service.get_for_owner(project_id, owner_id=user.id)
    return ApiResponse(
        success=True,
        message="Project retrieved successfully.",
        data=project,
    )


@router.patch(
    "/{project_id}",
    response_model=ApiResponse[ProjectData],
    summary="Update a project",
    description="Updates the owned project's name or description without changing its owner.",
)
async def update_project(
    project_id: UUID,
    payload: ProjectUpdate,
    user: CurrentUserDep,
    service: ProjectServiceDep,
) -> ApiResponse[ProjectData]:
    project = await service.update(project_id, user.id, payload)
    return ApiResponse(
        success=True,
        message="Project updated successfully.",
        data=project,
    )


@router.delete(
    "/{project_id}",
    response_model=ApiResponse[None],
    summary="Delete a project",
    description=(
        "Permanently deletes an owned project, its source files, and all related "
        "document, current processing result, and chunk rows. This cannot be undone."
    ),
)
async def delete_project(
    project_id: UUID,
    user: CurrentUserDep,
    service: DocumentIngestionServiceDep,
) -> ApiResponse[None]:
    await service.delete_project(project_id, owner_id=user.id)
    return ApiResponse(
        success=True,
        message="Project and all related data deleted successfully.",
    )


@router.get(
    "/{project_id}/documents",
    response_model=ApiResponse[PaginatedData[DocumentData]],
    summary="List project documents",
    description="Returns document metadata for an owned project with database pagination.",
)
async def list_project_documents(
    project_id: UUID,
    user: CurrentUserDep,
    service: DocumentIngestionServiceDep,
    limit: Annotated[
        int, Query(ge=MIN_PAGE_LIMIT, le=MAX_PAGE_LIMIT)
    ] = DEFAULT_PAGE_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ApiResponse[PaginatedData[DocumentData]]:
    page = await service.list_for_project(
        project_id,
        owner_id=user.id,
        limit=limit,
        offset=offset,
    )
    return ApiResponse(
        success=True,
        message="Project documents retrieved successfully.",
        data=page,
    )
