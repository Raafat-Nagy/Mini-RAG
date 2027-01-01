"""Qdrant implementation of the vector store contract."""

import re
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import UUID

from langchain_core.embeddings import Embeddings
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from app.ai.exceptions import AIModelDimensionMismatchError
from app.modules.rag.exceptions import VectorStoreUnreachableError
from app.modules.rag.vector_db.base import ChunkVector, SearchMode, VectorMatch

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"
# Lexical half of a hybrid query, computed by the Qdrant server itself.
BM25_MODEL = "qdrant/bm25"
ARABIC_LETTER = re.compile(r"[\u0621-\u064a]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
# Spelling variants of the same Arabic word; diacritics and tatweel are dropped.
ARABIC_VARIANTS = str.maketrans(
    "\u0623\u0625\u0622\u0649\u0629",  # alef with hamza or madda, alef maqsura, ta marbuta
    "\u0627\u0627\u0627\u064a\u0647",  # bare alef, ya, ha
    "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0670\u0640",
)
# llama.cpp rejects inputs longer than its batch, and one failed request would
# drop every vector in the batch.
UPSERT_BATCH_SIZE = 16
# Each half of a hybrid query returns a wider pool than the page itself.
DEFAULT_CANDIDATES = 20
SCROLL_PAGE_SIZE = 1000
RRF_K = 60


@asynccontextmanager
async def _reports_unreachable() -> AsyncGenerator[None]:
    """Name the stopped server, so a failed job or answer can say what to check."""
    try:
        yield
    except ResponseHandlingException as error:
        raise VectorStoreUnreachableError() from error


class QdrantStore:
    """Thin adapter over an async qdrant-client: dense plus optional bm25."""

    def __init__(
        self,
        client: AsyncQdrantClient,
        *,
        collection: str,
        embeddings: Embeddings,
        dense_size: int,
        sparse: bool = True,
        dense_weight: float = 0.5,
        candidates: int = DEFAULT_CANDIDATES,
    ) -> None:
        self._client = client
        self._collection = collection
        self._embeddings = embeddings
        self._dense_size = dense_size
        self._sparse = sparse
        self._dense_weight = dense_weight
        self._candidates = candidates

    @classmethod
    async def connect(
        cls,
        *,
        url: str,
        collection: str,
        embeddings: Embeddings,
        dense_size: int,
        api_key: str | None = None,
        sparse: bool = True,
        dense_weight: float = 0.5,
        candidates: int = DEFAULT_CANDIDATES,
    ) -> "QdrantStore":
        # cloud_inference sends BM25 text to the server instead of a local model.
        client = AsyncQdrantClient(
            url=url, api_key=api_key, timeout=30, cloud_inference=True
        )
        store = cls(
            client,
            collection=collection,
            embeddings=embeddings,
            dense_size=dense_size,
            sparse=sparse,
            dense_weight=dense_weight,
            candidates=candidates,
        )
        try:
            await store._ensure_collection()
        except BaseException:
            await client.close()
            raise
        return store

    @_reports_unreachable()
    async def _ensure_collection(self) -> None:
        """Check the named dense vector or create a collection for this model."""
        if await self._client.collection_exists(self._collection):
            info = await self._client.get_collection(self._collection)
            vectors = info.config.params.vectors
            dense = vectors.get(DENSE_VECTOR) if isinstance(vectors, dict) else None
            if dense is None:
                raise AIModelDimensionMismatchError(
                    f"Qdrant collection '{self._collection}' has no named "
                    f"'{DENSE_VECTOR}' vector. Use a new QDRANT_COLLECTION."
                )
            if dense.size != self._dense_size:
                raise AIModelDimensionMismatchError(
                    f"The embeddings model returns {self._dense_size} values, but "
                    f"Qdrant collection '{self._collection}' expects {dense.size}. "
                    "Use a new QDRANT_COLLECTION and rebuild embeddings."
                )
            return

        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config={
                DENSE_VECTOR: models.VectorParams(
                    size=self._dense_size, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config=(
                {
                    SPARSE_VECTOR: models.SparseVectorParams(
                        # bm25 needs the document frequencies at query time.
                        modifier=models.Modifier.IDF
                    )
                }
                if self._sparse
                else {}
            ),
        )
        # Without this index every search would scan the whole collection.
        await self._client.create_payload_index(
            self._collection,
            "project_id",
            models.PayloadSchemaType.KEYWORD,
        )

    @_reports_unreachable()
    async def upsert(self, vectors: list[ChunkVector]) -> None:
        for start in range(0, len(vectors), UPSERT_BATCH_SIZE):
            batch = vectors[start : start + UPSERT_BATCH_SIZE]
            dense = await self._embeddings.aembed_documents(
                [vector.content for vector in batch]
            )
            points = [
                models.PointStruct(
                    id=str(vector.chunk_id),
                    vector=(
                        {
                            DENSE_VECTOR: embedding,
                            SPARSE_VECTOR: _bm25(vector.content),
                        }
                        if self._sparse
                        else {DENSE_VECTOR: embedding}
                    ),
                    payload={
                        "project_id": str(vector.project_id),
                        "content": vector.content,
                    },
                )
                for vector, embedding in zip(batch, dense, strict=True)
            ]
            await self._client.upsert(
                collection_name=self._collection, points=points, wait=True
            )

    @_reports_unreachable()
    async def existing_ids(self, *, project_id: UUID) -> set[UUID]:
        ids: set[UUID] = set()
        offset = None
        while True:
            points, offset = await self._client.scroll(
                collection_name=self._collection,
                scroll_filter=models.Filter(must=[_in_project(project_id)]),
                limit=SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            ids.update(UUID(str(point.id)) for point in points)
            if offset is None:
                return ids

    @_reports_unreachable()
    async def delete_stale(self, *, project_id: UUID, keep: list[UUID]) -> None:
        """Remove vectors left by deleted or reprocessed documents."""
        await self._client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[_in_project(project_id)],
                    must_not=(
                        [models.HasIdCondition(has_id=[str(item) for item in keep])]
                        if keep
                        else None
                    ),
                )
            ),
            wait=True,
        )

    @_reports_unreachable()
    async def score_dense(
        self, *, project_id: UUID, query: str, chunk_ids: list[UUID]
    ) -> dict[UUID, float]:
        """Cosine similarity of the query against the given chunks."""
        if not chunk_ids:
            return {}

        vector = await self._embeddings.aembed_query(query)
        points = await self._client.retrieve(
            collection_name=self._collection,
            ids=[str(chunk_id) for chunk_id in chunk_ids],
            with_vectors=[DENSE_VECTOR],
            with_payload=False,
        )

        scores: dict[UUID, float] = {}
        for point in points:
            if not isinstance(point.vector, dict):
                continue
            stored = cast(list[float], point.vector.get(DENSE_VECTOR) or [])
            if stored:
                scores[UUID(str(point.id))] = _cosine(
                    vector, [float(value) for value in stored]
                )
        return scores

    @_reports_unreachable()
    async def search(
        self,
        *,
        project_id: UUID,
        query: str,
        limit: int = 10,
        mode: SearchMode = SearchMode.DENSE,
        hybrid_weight: float | None = None,
    ) -> list[VectorMatch]:
        project_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="project_id",
                    match=models.MatchValue(value=str(project_id)),
                )
            ]
        )
        dense_query = await self._embeddings.aembed_query(query)

        if mode is SearchMode.HYBRID and self._sparse:
            weight = _weight(hybrid_weight, self._dense_weight)
            candidates = max(limit, self._candidates)
            response = await self._client.query_points(
                collection_name=self._collection,
                prefetch=[
                    models.Prefetch(
                        query=dense_query,
                        using=DENSE_VECTOR,
                        filter=project_filter,
                        limit=candidates,
                    ),
                    models.Prefetch(
                        query=_bm25(query),
                        using=SPARSE_VECTOR,
                        filter=project_filter,
                        limit=candidates,
                    ),
                ],
                # Weights follow the prefetch order: dense first, lexical second.
                query=models.RrfQuery(
                    rrf=models.Rrf(k=RRF_K, weights=[weight, 1.0 - weight])
                ),
                limit=limit,
                with_payload=True,
            )
            return _matches(response.points, relative=True)

        response = await self._client.query_points(
            collection_name=self._collection,
            query=dense_query,
            using=DENSE_VECTOR,
            query_filter=project_filter,
            limit=limit,
            with_payload=True,
        )
        return _matches(response.points, relative=False)


async def ping(*, url: str, api_key: str | None, timeout: int) -> None:
    """Raise unless the server answers and accepts the API key."""
    client = AsyncQdrantClient(url=url, api_key=api_key, timeout=timeout)
    try:
        await client.get_collections()
    finally:
        await client.close()


async def delete_project_vectors(
    *,
    url: str,
    api_key: str | None,
    collection: str,
    project_id: UUID,
    chunk_ids: list[UUID] | None,
    timeout: int,
) -> None:
    """Delete the given chunks, or every vector of the project when None.

    Unlike QdrantStore.connect, this needs no embeddings model.
    """
    client = AsyncQdrantClient(url=url, api_key=api_key, timeout=timeout)
    try:
        # Nothing was indexed yet if the collection does not exist.
        if not await client.collection_exists(collection):
            return

        must: list[models.Condition] = [_in_project(project_id)]
        if chunk_ids is not None:
            must.append(models.HasIdCondition(has_id=[str(item) for item in chunk_ids]))
        await client.delete(
            collection_name=collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=must)),
            wait=True,
        )
    finally:
        await client.close()


def _bm25(text: str) -> models.Document:
    """Text for BM25, stemmed in the language most of its letters belong to.

    Chunks and queries both go through here, so their words match. Changing it
    requires rebuilding the vectors with mode "all".
    """
    arabic = len(ARABIC_LETTER.findall(text))
    is_arabic = arabic > 0 and arabic >= len(LATIN_LETTER.findall(text))
    return models.Document(
        text=text.translate(ARABIC_VARIANTS),
        model=BM25_MODEL,
        options={"language": "arabic" if is_arabic else "english"},
    )


def _in_project(project_id: UUID) -> models.FieldCondition:
    return models.FieldCondition(
        key="project_id", match=models.MatchValue(value=str(project_id))
    )


def _cosine(left: list[float], right: list[float]) -> float:
    """Cosine similarity clamped to 0..1, matching the rest of the contract."""
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if not left_norm or not right_norm:
        return 0.0
    return max(0.0, min(1.0, dot / (left_norm * right_norm)))


def _weight(value: float | None, fallback: float) -> float:
    """Clamp the caller's weight, falling back to the configured balance."""
    if value is None:
        return fallback
    return max(0.0, min(1.0, value))


def _matches(points: list[Any], *, relative: bool) -> list[VectorMatch]:
    """Map scored points onto the contract, scaled into 0..1.

    Dense cosine scores are already similarities. Fused scores are ranks that
    depend on Qdrant's own RRF constant, so the best hit of the response is
    scaled to 1.0 and the rest follow it.
    """
    best = max((float(point.score) for point in points), default=0.0)
    matches: list[VectorMatch] = []
    for point in points:
        score = float(point.score)
        if relative:
            score = score / best if best > 0 else 0.0
        payload = point.payload or {}
        matches.append(
            VectorMatch(
                chunk_id=UUID(str(point.id)),
                content=str(payload.get("content", "")),
                score=max(0.0, min(1.0, score)),
            )
        )
    return matches
