from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Body, Query, status

from app.api.deps import SettingsDep
from app.api.responses import ApiResponse
from app.modules.auth.deps import CurrentUserDep
from app.modules.documents.deps import DocumentProcessingServiceDep
from app.modules.documents.schemas.processing import (
    PROCESS_TASK,
    PROCESSING_REQUEST_EXAMPLES,
    ChunkData,
    ProcessingDefaults,
    ProcessingRequest,
    ProjectProcessingRequest,
)
from app.modules.documents.services.processing import resolve_chunk_config
from app.modules.jobs.deps import JobServiceDep
from app.modules.jobs.public import JobData
from app.pagination import (
    DEFAULT_PAGE_LIMIT,
    MAX_PAGE_LIMIT,
    MIN_PAGE_LIMIT,
    PaginatedData,
)

router = APIRouter()


@router.get(
    "/processing/defaults",
    response_model=ApiResponse[ProcessingDefaults],
    summary="Get the default chunk settings",
    description="Returns the values used when a processing request omits them.",
)
async def get_processing_defaults(
    settings: SettingsDep, _: CurrentUserDep
) -> ApiResponse[ProcessingDefaults]:
    return ApiResponse(
        success=True,
        message="Default chunk settings.",
        data=ProcessingDefaults(
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
        ),
    )


@router.post(
    "/projects/{project_id}/documents/process",
    response_model=ApiResponse[JobData],
    status_code=status.HTTP_202_ACCEPTED,
    summary="Process project documents",
    description=(
        "Queues a job that processes documents using the requested mode and optional chunk_size and "
        "chunk_overlap values; omitted values use application Settings. chunk_size "
        "must be greater than zero, chunk_overlap must be nonnegative and smaller "
        "than the effective chunk_size. Mode 'pending' processes documents "
        "without a matching successful result for their current source content and "
        "configuration; mode 'all' forces replacement. document_ids limits the job to "
        "some documents. Replacements are transactional "
        "and failed attempts preserve the last successful result and chunks. The original "
        "files and document metadata are preserved. Follow the job at GET /jobs/{job_id}."
    ),
)
async def process_project_documents(
    project_id: UUID,
    settings: SettingsDep,
    jobs: JobServiceDep,
    user: CurrentUserDep,
    payload: ProjectProcessingRequest = Body(
        default=ProjectProcessingRequest(),
        openapi_examples=PROCESSING_REQUEST_EXAMPLES,
    ),
) -> ApiResponse[JobData]:
    resolve_chunk_config(settings, payload.chunk_size, payload.chunk_overlap)
    job = await jobs.submit(
        project_id,
        user.id,
        kind="process",
        steps=[PROCESS_TASK],
        params={PROCESS_TASK: payload.model_dump(mode="json")},
    )
    return ApiResponse(success=True, message="Document processing queued.", data=job)


@router.post(
    "/documents/{document_id}/process",
    response_model=ApiResponse[JobData],
    status_code=status.HTTP_202_ACCEPTED,
    summary="Process one document",
    description=(
        "Queues a job that processes one owned document using optional chunk_size and "
        "chunk_overlap values; omitted values use application Settings. chunk_size "
        "must be greater than zero, chunk_overlap must be nonnegative and smaller "
        "than the effective chunk_size. Mode 'pending' skips an unchanged successful "
        "result; mode 'all' forces replacement. A failed attempt preserves the "
        "previous successful result. Follow the job at GET /jobs/{job_id}; its "
        "result holds the document's status and a preview of its chunks."
    ),
)
async def process_document(
    document_id: UUID,
    settings: SettingsDep,
    service: DocumentProcessingServiceDep,
    jobs: JobServiceDep,
    user: CurrentUserDep,
    payload: ProcessingRequest = Body(
        default=ProcessingRequest(),
        openapi_examples=PROCESSING_REQUEST_EXAMPLES,
    ),
) -> ApiResponse[JobData]:
    resolve_chunk_config(settings, payload.chunk_size, payload.chunk_overlap)
    project_id = await service.get_project_id(document_id, user.id)
    job = await jobs.submit(
        project_id,
        user.id,
        kind="process_document",
        steps=[PROCESS_TASK],
        params={
            PROCESS_TASK: {**payload.model_dump(), "document_id": str(document_id)}
        },
    )
    return ApiResponse(success=True, message="Document processing queued.", data=job)


@router.get(
    "/documents/{document_id}/chunks",
    response_model=ApiResponse[PaginatedData[ChunkData]],
    summary="List the current document chunks",
    description=(
        "Returns chunks from the current successful processing result for an owned "
        "document. Returns an empty page when the document has no successful result."
    ),
)
async def list_document_chunks(
    document_id: UUID,
    service: DocumentProcessingServiceDep,
    user: CurrentUserDep,
    limit: Annotated[
        int, Query(ge=MIN_PAGE_LIMIT, le=MAX_PAGE_LIMIT)
    ] = DEFAULT_PAGE_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ApiResponse[PaginatedData[ChunkData]]:
    page = await service.list_chunks(
        document_id,
        owner_id=user.id,
        limit=limit,
        offset=offset,
    )
    return ApiResponse(
        success=True,
        message="Current document chunks retrieved successfully.",
        data=page,
    )
