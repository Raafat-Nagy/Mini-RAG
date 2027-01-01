"""Background work of the RAG module."""

import asyncio
from typing import Any

from celery import Task, shared_task
from openai import APIStatusError
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.model_runtime import ModelRuntime
from app.config.settings import Settings
from app.db.session import get_engine
from app.exceptions.infrastructure import DatabaseNotConfiguredError
from app.modules.jobs.public import JobWork, run_job_step
from app.modules.rag.deps import get_embedding_service
from app.modules.rag.exceptions import ChunkTooLongError, reports_embeddings
from app.modules.rag.schemas.embedding import EMBED_TASK
from app.modules.rag.vector_db import VectorStore
from app.modules.rag.vector_db.factory import build_vector_store

_vector_store: VectorStore | None = None


@shared_task(bind=True, name=EMBED_TASK, max_retries=None)
def build_embeddings(self: Task, job_id: str) -> None:
    run_job_step(self, job_id, _build_embeddings)


async def _build_embeddings(
    session: AsyncSession, settings: Settings, work: JobWork
) -> dict[str, Any]:
    try:
        with reports_embeddings():
            service = get_embedding_service(session, await _get_vector_store(settings))
            result = await service.build_for_project(
                work.project_id, work.owner_id, **work.options
            )
    except APIStatusError as error:
        # llama.cpp answers 500 with this text; OpenAI names the context length.
        if "too large to process" in str(error) or "context length" in str(error):
            raise ChunkTooLongError() from error
        raise
    return result.model_dump(mode="json")


async def _get_vector_store(settings: Settings) -> VectorStore:
    """Build the store once per worker process, which runs one task at a time."""
    global _vector_store
    if _vector_store is None:
        if not settings.database_url:
            raise DatabaseNotConfiguredError()
        runtime = ModelRuntime(settings)
        _vector_store = await build_vector_store(
            engine=get_engine(settings.database_url),
            embeddings=runtime.get_embeddings(),
            dense_size=await asyncio.to_thread(runtime.get_embeddings_dimension),
            settings=settings,
        )
    return _vector_store
