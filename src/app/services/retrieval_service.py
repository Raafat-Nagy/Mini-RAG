"""Search a project's chunks by meaning."""

from uuid import UUID

from app.config.settings import Settings
from app.infrastructure.vector_db.base import SearchMode, VectorStore
from app.repositories.chunk_repository import ChunkRepository
from app.schemas.search import SearchHitData, SearchRequest
from app.services.project_service import ProjectService


class RetrievalService:
    def __init__(
        self,
        *,
        chunks: ChunkRepository,
        store: VectorStore,
        projects: ProjectService,
        settings: Settings,
    ) -> None:
        self._chunks = chunks
        self._store = store
        self._projects = projects
        self._settings = settings

    async def search(
        self, project_id: UUID, owner_id: UUID, payload: SearchRequest
    ) -> list[SearchHitData]:
        """Return the closest chunks of one project the user owns."""
        await self._projects.get_for_owner(project_id, owner_id)

        matches = await self._store.search(
            project_id=project_id,
            query=payload.query,
            limit=payload.limit,
            mode=SearchMode(payload.mode or self._settings.search_mode),
            hybrid_weight=self._settings.hybrid_dense_weight,
        )
        refs = await self._chunks.document_refs([match.chunk_id for match in matches])

        return [
            SearchHitData(
                chunk_id=match.chunk_id,
                document_id=refs[match.chunk_id][0],
                filename=refs[match.chunk_id][1],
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
        return await self._store.score_dense(
            project_id=project_id, query=query, chunk_ids=chunk_ids
        )
