"""pgvector implementation of the vector store contract."""

from dataclasses import replace
from uuid import UUID

from langchain_core.embeddings import Embeddings
from langchain_postgres.v2.async_vectorstore import AsyncPGVectorStore
from langchain_postgres.v2.engine import PGEngine
from langchain_postgres.v2.hybrid_search_config import (
    HybridSearchConfig,
    weighted_sum_ranking,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine

from app.ai.exceptions import AIModelDimensionMismatchError
from app.modules.rag.models import EMBEDDING_DIMENSIONS, ChunkEmbedding
from app.modules.rag.vector_db.base import ChunkVector, SearchMode, VectorMatch

TABLE_NAME = "chunk_embeddings"
TSV_COLUMN = "tsv"
TSV_INDEX_NAME = "ix_chunk_embeddings_tsv"
# 'simple' splits on words without stemming, so it works for any language.
# The library default ('english') turns Arabic text into useless lexemes.
TSV_LANGUAGE = "pg_catalog.simple"
# Each half of a hybrid query returns a wider pool than the page itself.
DEFAULT_CANDIDATES = 20
# Small batches: llama.cpp rejects inputs longer than its configured batch, and
# one failed request would drop every vector in the batch.
UPSERT_BATCH_SIZE = 16


def _similarity(distance: float) -> float:
    """Turn a cosine distance (0 = identical) into a 0..1 similarity."""
    return max(0.0, min(1.0, 1.0 - distance))


def _fusion_weights(dense_weight: float) -> dict[str, float]:
    return {
        "primary_results_weight": dense_weight,
        "secondary_results_weight": 1.0 - dense_weight,
    }


def _weight(value: float | None, fallback: float) -> float:
    """Clamp the caller's weight, falling back to the configured balance."""
    if value is None:
        return fallback
    return max(0.0, min(1.0, value))


def _hybrid_similarity(score: float, best: float) -> float:
    """Scale a fused rank score so the best hit of the response is 1.0."""
    return max(0.0, min(1.0, score / best)) if best > 0 else 0.0


def _hybrid_config(dense_weight: float, candidates: int) -> HybridSearchConfig:
    """The hybrid template; every search takes a fresh copy of it.

    The two lists are fused by a weighted sum of their normalised scores, so a
    weight of 1.0 behaves like dense search and 0.0 like the lexical one alone.
    """
    return HybridSearchConfig(
        tsv_column=TSV_COLUMN,
        tsv_lang=TSV_LANGUAGE,
        fusion_function=weighted_sum_ranking,
        fusion_function_parameters=_fusion_weights(dense_weight),
        primary_top_k=candidates,
        secondary_top_k=candidates,
        index_name=TSV_INDEX_NAME,
    )


class PgVectorStore:
    """Thin adapter over langchain_postgres' AsyncPGVectorStore."""

    def __init__(
        self,
        store: AsyncPGVectorStore,
        hybrid: HybridSearchConfig | None = None,
        *,
        dense_weight: float = 0.5,
        engine: AsyncEngine | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        self._store = store
        self._dense_weight = dense_weight
        self._engine = engine
        self._embeddings = embeddings
        self._hybrid = hybrid or _hybrid_config(dense_weight, DEFAULT_CANDIDATES)

    @classmethod
    async def connect(
        cls,
        *,
        engine: AsyncEngine,
        embeddings: Embeddings,
        dense_size: int,
        dense_weight: float = 0.5,
        candidates: int = DEFAULT_CANDIDATES,
    ) -> "PgVectorStore":
        if dense_size != EMBEDDING_DIMENSIONS:
            raise AIModelDimensionMismatchError(
                f"The embeddings model returns {dense_size} values, but pgvector "
                f"stores vector({EMBEDDING_DIMENSIONS}). Use a compatible model, "
                "migrate the column, or switch to Qdrant."
            )

        hybrid = _hybrid_config(dense_weight, candidates)
        store = await AsyncPGVectorStore.create(
            engine=PGEngine.from_engine(engine=engine),
            table_name=TABLE_NAME,
            embedding_service=embeddings,
            id_column="chunk_id",
            content_column="content",
            embedding_column="embedding",
            metadata_columns=["project_id"],
            metadata_json_column="langchain_metadata",
            hybrid_search_config=hybrid,
        )
        return cls(
            store,
            hybrid,
            dense_weight=dense_weight,
            engine=engine,
            embeddings=embeddings,
        )

    async def upsert(self, vectors: list[ChunkVector]) -> None:
        for start in range(0, len(vectors), UPSERT_BATCH_SIZE):
            batch = vectors[start : start + UPSERT_BATCH_SIZE]
            await self._store.aadd_texts(
                texts=[vector.content for vector in batch],
                metadatas=[{"project_id": str(vector.project_id)} for vector in batch],
                ids=[str(vector.chunk_id) for vector in batch],
            )

    async def existing_ids(self, *, project_id: UUID) -> set[UUID]:
        if self._engine is None:
            raise RuntimeError("existing_ids needs store.connect()")

        statement = select(ChunkEmbedding.chunk_id).where(
            ChunkEmbedding.project_id == project_id
        )
        async with self._engine.connect() as connection:
            return set((await connection.execute(statement)).scalars())

    async def delete_stale(self, *, project_id: UUID, keep: list[UUID]) -> None:
        """Nothing to do: deleting a chunk cascades to its vector row."""

    async def score_dense(
        self, *, project_id: UUID, query: str, chunk_ids: list[UUID]
    ) -> dict[UUID, float]:
        """Cosine similarity of the query against the given chunks."""
        if not chunk_ids:
            return {}
        if self._engine is None or self._embeddings is None:
            raise RuntimeError("score_dense needs store.connect()")

        vector = await self._embeddings.aembed_query(query)
        statement = select(
            ChunkEmbedding.chunk_id,
            (1 - ChunkEmbedding.embedding.cosine_distance(vector)).label("score"),
        ).where(
            ChunkEmbedding.chunk_id.in_(chunk_ids),
            ChunkEmbedding.project_id == project_id,
        )
        async with self._engine.connect() as connection:
            rows = (await connection.execute(statement)).all()

        return {chunk_id: max(0.0, min(1.0, float(score))) for chunk_id, score in rows}

    async def search(
        self,
        *,
        project_id: UUID,
        query: str,
        limit: int = 10,
        mode: SearchMode = SearchMode.DENSE,
        hybrid_weight: float | None = None,
    ) -> list[VectorMatch]:
        hybrid = mode is SearchMode.HYBRID
        results = await self._store.asimilarity_search_with_score(
            query=query,
            k=limit,
            filter={"project_id": {"$eq": str(project_id)}},
            # The store writes the query into fts_query and the top-k into the
            # fusion parameters, so every hybrid call gets its own config.
            hybrid_search_config=(
                replace(
                    self._hybrid,
                    fts_query="",
                    # Each half must offer at least as many rows as are asked for.
                    primary_top_k=max(limit, self._hybrid.primary_top_k),
                    secondary_top_k=max(limit, self._hybrid.secondary_top_k),
                    fusion_function_parameters=_fusion_weights(
                        _weight(hybrid_weight, self._dense_weight)
                    ),
                )
                if hybrid
                else None
            ),
        )

        best = max((distance for _, distance in results), default=0.0)
        matches: list[VectorMatch] = []
        for document, distance in results:
            if document.id is None:
                continue
            matches.append(
                VectorMatch(
                    chunk_id=UUID(str(document.id)),
                    content=document.page_content,
                    score=(
                        _hybrid_similarity(distance, best)
                        if hybrid
                        else _similarity(distance)
                    ),
                )
            )
        return matches
