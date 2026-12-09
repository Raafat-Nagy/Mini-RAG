from uuid import UUID

from fastapi import APIRouter

from app.api.deps import (
    CurrentUserDep,
    EmbeddingServiceDep,
    RagServiceDep,
    RetrievalServiceDep,
)
from app.schemas.rag import RagData, RagRequest
from app.schemas.responses import ApiResponse
from app.schemas.search import EmbeddingBuildData, SearchData, SearchRequest

router = APIRouter()


@router.post(
    "/{project_id}/embeddings",
    response_model=ApiResponse[EmbeddingBuildData],
    summary="Build the vectors of a project's chunks",
    description=(
        "Embeds every chunk of the project's current processing results and "
        "writes them to the vector store. Running it again is safe: rows are "
        "upserted on the chunk id."
    ),
)
async def build_embeddings(
    project_id: UUID,
    user: CurrentUserDep,
    service: EmbeddingServiceDep,
) -> ApiResponse[EmbeddingBuildData]:
    chunks = await service.build_for_project(project_id, owner_id=user.id)
    return ApiResponse(
        success=True,
        message="Embeddings built successfully.",
        data=EmbeddingBuildData(project_id=project_id, chunks=chunks),
    )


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


@router.post(
    "/{project_id}/chat",
    response_model=ApiResponse[RagData],
    tags=["Chat"],
    summary="Answer a question from a project's documents",
    description=(
        "Retrieves the closest chunks of this project, asks the configured chat "
        "model to answer from them only, and returns the answer with the excerpts "
        "it was allowed to use. Retrieval follows `mode` (or SEARCH_MODE), and "
        "the excerpts are always filtered by their cosine similarity. When nothing "
        "relevant is found, the answer says so and the model is not called."
    ),
)
async def project_chat(
    project_id: UUID,
    payload: RagRequest,
    user: CurrentUserDep,
    service: RagServiceDep,
) -> ApiResponse[RagData]:
    answer = await service.answer(project_id, owner_id=user.id, payload=payload)
    return ApiResponse(
        success=True,
        message="Answer generated.",
        data=answer,
    )
