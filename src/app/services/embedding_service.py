"""Write the vectors of a project's chunks into the vector store."""

from uuid import UUID

from app.ai.model_runtime import ModelRuntime
from app.exceptions.ai import AIModelDimensionMismatchError
from app.infrastructure.vector_db.base import ChunkVector, VectorStore
from app.models.chunk_embedding import EMBEDDING_DIMENSIONS
from app.repositories.chunk_repository import ChunkRepository
from app.services.project_service import ProjectService


class EmbeddingService:
    def __init__(
        self,
        *,
        chunks: ChunkRepository,
        store: VectorStore,
        runtime: ModelRuntime,
        projects: ProjectService,
    ) -> None:
        self._chunks = chunks
        self._store = store
        self._runtime = runtime
        self._projects = projects

    async def build_for_project(self, project_id: UUID, owner_id: UUID) -> int:
        """Embed every chunk of the project and return how many were written."""
        await self._projects.get_for_owner(project_id, owner_id)

        measured = self._runtime.get_embeddings_dimension()
        if measured != EMBEDDING_DIMENSIONS:
            raise AIModelDimensionMismatchError(
                f"The embeddings model returns {measured} values, but "
                f"chunk_embeddings stores {EMBEDDING_DIMENSIONS}. Point "
                "EMBEDDINGS_MODEL at a model with a matching dimension."
            )

        rows = await self._chunks.list_for_project(
            project_id=project_id, owner_user_id=owner_id
        )
        await self._store.upsert(
            [
                ChunkVector(chunk_id=chunk_id, project_id=row_project_id, content=text)
                for chunk_id, row_project_id, text in rows
            ]
        )
        return len(rows)
