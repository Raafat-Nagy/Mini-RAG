from uuid import UUID

from fastapi import APIRouter, Body, status

from app.api.deps import SettingsDep
from app.api.responses import ApiResponse
from app.modules.auth.deps import CurrentUserDep
from app.modules.documents.public import (
    PROCESS_TASK,
    PROCESSING_REQUEST_EXAMPLES,
    ProjectProcessingRequest,
    resolve_chunk_config,
)
from app.modules.jobs.deps import JobServiceDep
from app.modules.jobs.public import JobData
from app.modules.rag.deps import RetrievalServiceDep
from app.modules.rag.public import (
    EmbeddingBuildRequest,
    SearchData,
    SearchRequest,
)
from app.modules.rag.schemas.embedding import EMBED_TASK

router = APIRouter()


@router.post(
    "/{project_id}/index",
    response_model=ApiResponse[JobData],
    status_code=status.HTTP_202_ACCEPTED,
    summary="Process documents, then build their vectors",
    description=(
        "Queues one job that processes the project's documents and then embeds the "
        "new chunks. Accepts the same options as document processing, including "
        "document_ids to process only some files. Files that "
        "fail are reported in the result and do not stop the others. Follow the job "
        "at GET /jobs/{job_id}."
    ),
)
async def index_project(
    project_id: UUID,
    user: CurrentUserDep,
    settings: SettingsDep,
    jobs: JobServiceDep,
    payload: ProjectProcessingRequest = Body(
        default=ProjectProcessingRequest(),
        openapi_examples=PROCESSING_REQUEST_EXAMPLES,
    ),
) -> ApiResponse[JobData]:
    resolve_chunk_config(settings, payload.chunk_size, payload.chunk_overlap)
    job = await jobs.submit(
        project_id,
        user.id,
        kind="index",
        steps=[PROCESS_TASK, EMBED_TASK],
        params={PROCESS_TASK: payload.model_dump(mode="json")},
    )
    return ApiResponse(success=True, message="Indexing queued.", data=job)


@router.post(
    "/{project_id}/embeddings",
    response_model=ApiResponse[JobData],
    status_code=status.HTTP_202_ACCEPTED,
    summary="Build the vectors of a project's chunks",
    description=(
        "Queues a job that embeds the chunks of the project's current processing results and writes "
        "them to the vector store. Mode 'pending' (the default) embeds only chunks "
        "without a vector; mode 'all' embeds every chunk again and is required "
        "after changing the embeddings model. Both remove the vectors of chunks "
        "that no longer exist. Follow the job at GET /jobs/{job_id}."
    ),
)
async def build_embeddings(
    project_id: UUID,
    user: CurrentUserDep,
    jobs: JobServiceDep,
    payload: EmbeddingBuildRequest = Body(default=EmbeddingBuildRequest()),
) -> ApiResponse[JobData]:
    job = await jobs.submit(
        project_id,
        user.id,
        kind="embed",
        steps=[EMBED_TASK],
        params={EMBED_TASK: payload.model_dump()},
    )
    return ApiResponse(success=True, message="Embedding build queued.", data=job)


@router.post(
    "/{project_id}/search",
    response_model=ApiResponse[SearchData],
    summary="Search a project's chunks by meaning",
    description=(
        "Embeds the query and returns the closest chunks from this project "
        "only, with the file each chunk came from. A request without mode uses "
        "the SEARCH_MODE default, which compares vectors only unless configured "
        "otherwise; mode=hybrid adds a lexical pass and fuses both rankings, so "
        "its scores are relative ranks scaled to 0..1, not cosine values."
    ),
)
async def search(
    project_id: UUID,
    payload: SearchRequest,
    user: CurrentUserDep,
    service: RetrievalServiceDep,
) -> ApiResponse[SearchData]:
    hits = await service.search(project_id, owner_id=user.id, payload=payload)
    return ApiResponse(
        success=True,
        message=f"Found {len(hits)} matching chunks.",
        data=SearchData(query=payload.query, count=len(hits), hits=hits),
    )
