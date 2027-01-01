from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Form, Query, UploadFile, status

from app.api.responses import ApiResponse
from app.modules.auth.deps import CurrentUserDep
from app.modules.documents.deps import DocumentIngestionServiceDep
from app.modules.documents.schemas.document import DocumentData, UploadData
from app.pagination import (
    DEFAULT_PAGE_LIMIT,
    MAX_PAGE_LIMIT,
    MIN_PAGE_LIMIT,
    PaginatedData,
)

project_router = APIRouter()
router = APIRouter()


@router.post(
    "/upload",
    response_model=ApiResponse[UploadData],
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document to a project",
    description=(
        "Accepts a validated TXT or PDF file and an owned project ID. The original "
        "file is stored locally and its metadata is saved in the database."
    ),
)
async def upload_document(
    service: DocumentIngestionServiceDep,
    user: CurrentUserDep,
    file: UploadFile = File(...),
    project_id: UUID = Form(...),
) -> ApiResponse[UploadData]:
    data = await service.ingest(
        filename=file.filename,
        read=file.read,
        project_id=project_id,
        owner_id=user.id,
    )
    return ApiResponse(
        success=True,
        message="Document uploaded, validated, and stored successfully.",
        data=data,
    )


@router.delete(
    "/{document_id}",
    response_model=ApiResponse[None],
    summary="Delete a document",
    description=(
        "Permanently deletes an owned document and its local source file. The current "
        "processing result and its chunks are deleted by database cascades."
    ),
)
async def delete_document(
    document_id: UUID,
    service: DocumentIngestionServiceDep,
    user: CurrentUserDep,
) -> ApiResponse[None]:
    await service.delete_document(document_id, owner_id=user.id)
    return ApiResponse(
        success=True,
        message="Document and its processing data deleted successfully.",
    )


@router.get(
    "/{document_id}",
    response_model=ApiResponse[DocumentData],
    summary="Get document details",
    description="Returns metadata only when the document belongs to the authenticated user.",
)
async def get_document(
    document_id: UUID,
    service: DocumentIngestionServiceDep,
    user: CurrentUserDep,
) -> ApiResponse[DocumentData]:
    document = await service.get_document(document_id, owner_id=user.id)
    return ApiResponse(
        success=True,
        message="Document retrieved successfully.",
        data=document,
    )


@project_router.get(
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
