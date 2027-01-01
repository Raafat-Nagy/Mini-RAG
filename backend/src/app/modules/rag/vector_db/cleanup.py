"""Remove Qdrant vectors when their document or project is deleted."""

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import Settings
from app.db.session import register_transaction_callbacks

logger = logging.getLogger(__name__)
# The request waits for the cleanup, so an unreachable server must fail quickly.
CLEANUP_TIMEOUT_SECONDS = 5


class VectorCleanup:
    """Schedule vector deletion for after the caller's transaction commits.

    It needs no embeddings model. With pgvector there is nothing to schedule: the
    database cascade removes the vectors.
    """

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self._session = session
        self._settings = settings

    def delete_chunks(self, project_id: UUID, chunk_ids: list[UUID]) -> None:
        if chunk_ids:
            self._schedule(project_id, chunk_ids)

    def delete_project(self, project_id: UUID) -> None:
        self._schedule(project_id, None)

    def _schedule(self, project_id: UUID, chunk_ids: list[UUID] | None) -> None:
        settings = self._settings
        qdrant_url = settings.qdrant_url
        if settings.vector_store_backend != "qdrant" or not qdrant_url:
            return

        async def delete_vectors() -> None:
            try:
                # Imported here because the qdrant extra is optional.
                from app.modules.rag.vector_db.providers.qdrant import (
                    delete_project_vectors,
                )

                await delete_project_vectors(
                    url=qdrant_url,
                    api_key=(
                        settings.qdrant_api_key.get_secret_value()
                        if settings.qdrant_api_key
                        else None
                    ),
                    collection=settings.qdrant_collection,
                    project_id=project_id,
                    chunk_ids=chunk_ids,
                    timeout=CLEANUP_TIMEOUT_SECONDS,
                )
            except Exception:
                # The rows are already gone, so the request must still succeed.
                logger.exception(
                    "Qdrant vectors were not deleted: collection=%s project_id=%s "
                    "chunks=%s",
                    settings.qdrant_collection,
                    project_id,
                    "all" if chunk_ids is None else len(chunk_ids),
                )

        register_transaction_callbacks(self._session, after_commit=delete_vectors)
