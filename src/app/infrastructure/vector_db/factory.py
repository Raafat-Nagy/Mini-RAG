"""Build the vector store provider for this process."""

from langchain_core.embeddings import Embeddings
from sqlalchemy.ext.asyncio import AsyncEngine

from app.config.settings import Settings
from app.exceptions import AIModelDimensionMismatchError, QdrantNotConfiguredError
from app.infrastructure.vector_db.base import VectorStore
from app.infrastructure.vector_db.providers.pgvector import PgVectorStore
from app.models.chunk_embedding import EMBEDDING_DIMENSIONS

# A qdrant collection is created with a fixed width, so an unset
# EMBEDDINGS_DIMENSION falls back to the width of the default model.
DEFAULT_DENSE_SIZE = EMBEDDING_DIMENSIONS


async def build_vector_store(
    *, engine: AsyncEngine, embeddings: Embeddings, settings: Settings
) -> VectorStore:
    """Return the vector store behind the contract.

    Providers live in ``providers/``. A provider is imported inside the branch
    that builds it, so an install without an optional client keeps working.
    """
    if settings.vector_store_backend == "qdrant":
        from app.infrastructure.vector_db.providers.qdrant import QdrantStore

        if not settings.qdrant_url:
            raise QdrantNotConfiguredError()

        return await QdrantStore.connect(
            url=settings.qdrant_url,
            api_key=(
                settings.qdrant_api_key.get_secret_value()
                if settings.qdrant_api_key
                else None
            ),
            collection=settings.qdrant_collection,
            embeddings=embeddings,
            dense_size=settings.embeddings_dimension or DEFAULT_DENSE_SIZE,
            dense_weight=settings.hybrid_dense_weight,
            candidates=settings.hybrid_candidates,
        )

    if (
        settings.embeddings_dimension is not None
        and settings.embeddings_dimension != EMBEDDING_DIMENSIONS
    ):
        raise AIModelDimensionMismatchError(
            f"EMBEDDINGS_DIMENSION is {settings.embeddings_dimension}, but the "
            f"pgvector table stores vector({EMBEDDING_DIMENSIONS}). Use a model "
            "with that width, switch to the qdrant backend, or add a migration "
            "with the new dimension."
        )

    return await PgVectorStore.connect(
        engine=engine,
        embeddings=embeddings,
        dense_weight=settings.hybrid_dense_weight,
        candidates=settings.hybrid_candidates,
    )
