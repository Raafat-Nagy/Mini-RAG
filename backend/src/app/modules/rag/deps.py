import asyncio
from functools import partial
from typing import Annotated, cast

from fastapi import Depends, Request

from app.ai.deps import ChatModelDep, ModelRuntimeDep
from app.api.deps import DbSessionDep, SettingsDep
from app.db.session import get_engine, release_connection
from app.exceptions.infrastructure import DatabaseNotConfiguredError
from app.modules.documents.public import DocumentChunks
from app.modules.projects.public import ProjectAccess
from app.modules.rag.exceptions import reports_embeddings
from app.modules.rag.services.indexing import EmbeddingService
from app.modules.rag.services.rag_service import RagService
from app.modules.rag.services.reranker import Reranker
from app.modules.rag.services.retrieval import RetrievalService
from app.modules.rag.vector_db import VectorStore
from app.modules.rag.vector_db.factory import build_vector_store

_vector_store_lock = asyncio.Lock()


async def get_vector_store(
    request: Request,
    runtime: ModelRuntimeDep,
    settings: SettingsDep,
    session: DbSessionDep,
) -> VectorStore:
    """Build the vector store once per app and reuse it."""
    store = getattr(request.app.state, "vector_store", None)
    if store is not None:
        return cast(VectorStore, store)

    # Building needs its own connection, and other requests wait for it here.
    await release_connection(session)
    async with _vector_store_lock:
        store = getattr(request.app.state, "vector_store", None)
        if store is None:
            if not settings.database_url:
                raise DatabaseNotConfiguredError()
            # The first probe can make a synchronous request to the model.
            with reports_embeddings():
                dense_size = await asyncio.to_thread(runtime.get_embeddings_dimension)
            store = await build_vector_store(
                engine=get_engine(settings.database_url),
                embeddings=runtime.get_embeddings(),
                dense_size=dense_size,
                settings=settings,
            )
            request.app.state.vector_store = store
    return cast(VectorStore, store)


VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]


def get_embedding_service(
    session: DbSessionDep,
    store: VectorStoreDep,
) -> EmbeddingService:
    return EmbeddingService(
        chunks=DocumentChunks(session),
        store=store,
        projects=ProjectAccess(session),
        release_connection=partial(release_connection, session),
    )


def get_retrieval_service(
    session: DbSessionDep,
    store: VectorStoreDep,
    settings: SettingsDep,
) -> RetrievalService:
    return RetrievalService(
        chunks=DocumentChunks(session),
        store=store,
        projects=ProjectAccess(session),
        settings=settings,
        release_connection=partial(release_connection, session),
    )


RetrievalServiceDep = Annotated[RetrievalService, Depends(get_retrieval_service)]


async def get_reranker(request: Request, settings: SettingsDep) -> Reranker | None:
    """Reuse one reranker per app; it loads its model on first use."""
    if not settings.reranker_model:
        return None
    reranker = getattr(request.app.state, "reranker", None)
    if reranker is None:
        reranker = Reranker(settings.reranker_model)
        request.app.state.reranker = reranker
    return cast(Reranker, reranker)


def get_rag_service(
    retrieval: RetrievalServiceDep,
    chat_model: ChatModelDep,
    settings: SettingsDep,
    reranker: Annotated[Reranker | None, Depends(get_reranker)],
) -> RagService:
    return RagService(
        retrieval=retrieval,
        chat_model=chat_model,
        settings=settings,
        reranker=reranker,
    )


RagServiceDep = Annotated[RagService, Depends(get_rag_service)]
