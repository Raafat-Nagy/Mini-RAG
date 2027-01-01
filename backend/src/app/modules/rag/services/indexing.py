"""Write the vectors of a project's chunks into the vector store."""

from collections.abc import Awaitable, Callable
from typing import Literal
from uuid import UUID

from app.modules.documents.public import DocumentChunks
from app.modules.projects.public import ProjectAccess
from app.modules.rag.schemas.embedding import EmbeddingBuildData
from app.modules.rag.vector_db.base import ChunkVector, VectorStore


class EmbeddingService:
    def __init__(
        self,
        *,
        chunks: DocumentChunks,
        store: VectorStore,
        projects: ProjectAccess,
        release_connection: Callable[[], Awaitable[None]],
    ) -> None:
        self._chunks = chunks
        self._store = store
        self._projects = projects
        self._release_connection = release_connection

    async def build_for_project(
        self,
        project_id: UUID,
        owner_id: UUID,
        *,
        mode: Literal["pending", "all"] = "pending",
    ) -> EmbeddingBuildData:
        """Embed new chunks (or all of them) and drop the stale vectors."""
        await self._projects.require_owner(project_id, owner_id)
        rows = await self._chunks.for_indexing(project_id, owner_id)
        await self._release_connection()
        # Chunk text never changes in place: reprocessing creates new chunk ids, so
        # an id that is already stored has an up-to-date vector.
        existing = (
            await self._store.existing_ids(project_id=project_id)
            if mode == "pending"
            else set()
        )
        pending = [row for row in rows if row[0] not in existing]
        await self._store.upsert(
            [
                ChunkVector(chunk_id=chunk_id, project_id=row_project_id, content=text)
                for chunk_id, row_project_id, text in pending
            ]
        )
        # Read again: documents may have changed while the vectors were built.
        current = await self._chunks.for_indexing(project_id, owner_id)
        await self._release_connection()
        await self._store.delete_stale(
            project_id=project_id, keep=[chunk_id for chunk_id, _, _ in current]
        )
        return EmbeddingBuildData(
            project_id=project_id,
            chunks=len(pending),
            skipped=len(rows) - len(pending),
        )
