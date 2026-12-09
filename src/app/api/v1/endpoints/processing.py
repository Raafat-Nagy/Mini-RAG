from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Body, Query
from fastapi.openapi.models import Example

from app.api.deps import CurrentUserDep, DocumentProcessingServiceDep
from app.schemas.processing import ChunkData, ProcessingRequest, ProjectProcessData
from app.schemas.responses import (
    DEFAULT_PAGE_LIMIT,
    MAX_PAGE_LIMIT,
    MIN_PAGE_LIMIT,
    ApiResponse,
    PaginatedData,
    ProcessData,
)

router = APIRouter()

PROCESSING_REQUEST_EXAMPLES: dict[str, Example] = {
    "pending_with_chunk_settings": {
        "summary": "Pending processing with explicit chunk settings",
        "value": {"mode": "pending", "chunk_size": 1000, "chunk_overlap": 200},
    }
}


@router.post(
    "/projects/{project_id}/documents/process",
    response_model=ApiResponse[ProjectProcessData],
    summary="Process project documents",
    description=(
        "Processes documents using the requested mode and optional chunk_size and "
        "chunk_overlap values; omitted values use application Settings. chunk_size "
        "must be greater than zero, chunk_overlap must be nonnegative and smaller "
        "than the effective chunk_size. Mode 'pending' processes documents "
        "without a matching successful result for their current source content and "
        "configuration; mode 'all' forces replacement. Replacements are transactional "
        "and failed attempts preserve the last successful result and chunks. The original "
        "files and document metadata are preserved. Processing is synchronous."
    ),
)
async def process_project_documents(
    project_id: UUID,
    service: DocumentProcessingServiceDep,
    user: CurrentUserDep,
    payload: ProcessingRequest = Body(
        default=ProcessingRequest(),
        openapi_examples=PROCESSING_REQUEST_EXAMPLES,
    ),
) -> ApiResponse[ProjectProcessData]:
    result = await service.process_project(
        project_id,
        owner_id=user.id,
        mode=payload.mode,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )
    message = f"Project documents processed using mode '{payload.mode}'."
    return ApiResponse(success=True, message=message, data=result)


@router.post(
    "/documents/{document_id}/process",
    response_model=ApiResponse[ProcessData],
    summary="Process one document",
    description=(
        "Processes one owned document using optional chunk_size and chunk_overlap "
        "values; omitted values use application Settings. chunk_size must be greater "
        "than zero, chunk_overlap must be nonnegative and smaller than the effective "
        "chunk_size. Mode 'pending' skips an unchanged successful "
        "result; mode 'all' forces replacement. A failed attempt preserves the "
        "previous successful result."
    ),
)
async def process_document(
    document_id: UUID,
    service: DocumentProcessingServiceDep,
    user: CurrentUserDep,
    payload: ProcessingRequest = Body(
        default=ProcessingRequest(),
        openapi_examples=PROCESSING_REQUEST_EXAMPLES,
    ),
) -> ApiResponse[ProcessData]:
    data = await service.process(
        document_id,
        owner_id=user.id,
        mode=payload.mode,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )
    messages = {
        "processed": "Document processed successfully.",
        "skipped": "Document already has a matching processing result.",
        "failed": "Document processing failed; any previous result was preserved.",
    }
    return ApiResponse(success=True, message=messages[data.status], data=data)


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
