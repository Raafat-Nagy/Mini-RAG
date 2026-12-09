from fastapi import APIRouter

from app.api.deps import EmbeddingsDep, RequireDebugDep, SettingsDep
from app.schemas.embedding import EmbeddingData, EmbeddingRequest
from app.schemas.responses import ApiResponse

router = APIRouter()


@router.post(
    "",
    response_model=ApiResponse[EmbeddingData],
    summary="Embed texts",
    description=(
        "Debug-only endpoint that returns the embeddings of the given texts. "
        "It is available only when DEBUG is enabled."
    ),
)
def embed_texts(
    payload: EmbeddingRequest,
    _: RequireDebugDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> ApiResponse[EmbeddingData]:
    vectors = embeddings.embed_documents(payload.texts)
    data = EmbeddingData(
        model=settings.embeddings_model or "",
        dimension=len(vectors[0]),
        count=len(vectors),
        vectors=vectors,
    )
    return ApiResponse(
        success=True,
        message=f"{len(vectors)} embeddings generated.",
        data=data,
    )
