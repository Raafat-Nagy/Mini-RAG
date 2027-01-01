"""Build the vector store provider for this process."""

from langchain_core.embeddings import Embeddings
from sqlalchemy.ext.asyncio import AsyncEngine

from app.config.settings import Settings
from app.modules.rag.exceptions import QdrantNotConfiguredError
from app.modules.rag.vector_db.base import VectorStore
from app.modules.rag.vector_db.providers.pgvector import PgVectorStore


async def build_vector_store(
    *,
    engine: AsyncEngine,
    embeddings: Embeddings,
    dense_size: int,
    settings: Settings,
) -> VectorStore:
    """Pass the model's measured output size to the selected backend."""
    if settings.vector_store_backend == "qdrant":
        from app.modules.rag.vector_db.providers.qdrant import QdrantStore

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
            dense_size=dense_size,
            dense_weight=settings.hybrid_dense_weight,
            candidates=settings.hybrid_candidates,
        )

    return await PgVectorStore.connect(
        engine=engine,
        embeddings=embeddings,
        dense_size=dense_size,
        dense_weight=settings.hybrid_dense_weight,
        candidates=settings.hybrid_candidates,
    )


async def check_qdrant(settings: Settings, timeout: int) -> None:
    """Raise unless the configured Qdrant server can be used."""
    from app.modules.rag.vector_db.providers.qdrant import ping

    if not settings.qdrant_url:
        raise QdrantNotConfiguredError()
    await ping(
        url=settings.qdrant_url,
        api_key=(
            settings.qdrant_api_key.get_secret_value()
            if settings.qdrant_api_key
            else None
        ),
        timeout=timeout,
    )
