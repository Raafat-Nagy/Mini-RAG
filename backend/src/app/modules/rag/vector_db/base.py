"""Contract for the vector store, so retrieval never imports a provider."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol
from uuid import UUID


class SearchMode(StrEnum):
    """How a query is matched against the stored vectors."""

    DENSE = "dense"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class ChunkVector:
    """One chunk ready to be embedded and written."""

    chunk_id: UUID
    project_id: UUID
    content: str


@dataclass(frozen=True, slots=True)
class VectorMatch:
    """One search hit: the chunk plus a 0..1 similarity."""

    chunk_id: UUID
    content: str
    score: float


class VectorStore(Protocol):
    """What the rest of the app is allowed to ask a vector database."""

    async def upsert(self, vectors: list[ChunkVector]) -> None: ...

    async def existing_ids(self, *, project_id: UUID) -> set[UUID]:
        """Chunk ids of the project that already have a vector."""
        ...

    async def delete_stale(self, *, project_id: UUID, keep: list[UUID]) -> None:
        """Remove the project's vectors whose chunks are not in `keep`."""
        ...

    async def search(
        self,
        *,
        project_id: UUID,
        query: str,
        limit: int = 10,
        mode: SearchMode = SearchMode.DENSE,
        hybrid_weight: float | None = None,
    ) -> list[VectorMatch]: ...

    async def score_dense(
        self, *, project_id: UUID, query: str, chunk_ids: list[UUID]
    ) -> dict[UUID, float]:
        """Cosine similarity of the query against specific chunks.

        Hybrid scores are fused ranks, so they cannot answer "is this chunk
        actually close to the question?". This returns the dense evidence for
        the chunks a hybrid search already picked.
        """
        ...
