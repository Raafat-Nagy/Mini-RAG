"""Search a project's chunks by meaning."""

from collections.abc import Awaitable, Callable
from uuid import UUID

from app.config.settings import Settings
from app.modules.documents.public import DocumentChunks
from app.modules.projects.public import ProjectAccess
from app.modules.rag.exceptions import reports_embeddings
from app.modules.rag.schemas.search import SearchHitData, SearchRequest
from app.modules.rag.vector_db.base import SearchMode, VectorStore


class RetrievalService:
    def __init__(
        self,
        *,
        chunks: DocumentChunks,
        store: VectorStore,
        projects: ProjectAccess,
        settings: Settings,
        release_connection: Callable[[], Awaitable[None]],
    ) -> None:
        self._chunks = chunks
        self._store = store
        self._projects = projects
        self._settings = settings
        self._release_connection = release_connection

    async def require_access(self, project_id: UUID, owner_id: UUID) -> None:
        """Check ownership, then free the connection before slow model calls."""
        await self._projects.require_owner(project_id, owner_id)
        await self._release_connection()

    async def search(
        self, project_id: UUID, owner_id: UUID, payload: SearchRequest
    ) -> list[SearchHitData]:
        """Return the closest chunks of one project the user owns."""
        await self.require_access(project_id, owner_id)

        with reports_embeddings():
            matches = await self._store.search(
                project_id=project_id,
                query=payload.query,
                limit=payload.limit,
                mode=SearchMode(payload.mode or self._settings.search_mode),
                hybrid_weight=self._settings.hybrid_dense_weight,
            )
        refs = await self._chunks.references(
            project_id, owner_id, [match.chunk_id for match in matches]
        )
        # Chat calls the model next, which can take many seconds.
        await self._release_connection()

        return [
            SearchHitData(
                chunk_id=match.chunk_id,
                document_id=refs[match.chunk_id][0],
                filename=refs[match.chunk_id][1],
                page=refs[match.chunk_id][2],
                score=round(match.score, 4),
                content=match.content,
            )
            for match in matches
            if match.chunk_id in refs
        ]

    async def dense_scores(
        self, project_id: UUID, query: str, chunk_ids: list[UUID]
    ) -> dict[UUID, float]:
        """Cosine similarity of the query against the given chunks."""
        with reports_embeddings():
            return await self._store.score_dense(
                project_id=project_id, query=query, chunk_ids=chunk_ids
            )
