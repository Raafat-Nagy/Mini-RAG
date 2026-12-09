"""The qdrant provider is optional, so these tests skip without its extra."""

import asyncio
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest

pytest.importorskip("qdrant_client")

from qdrant_client import models

from app.infrastructure.vector_db.base import ChunkVector, SearchMode
from app.infrastructure.vector_db.providers.qdrant import (
    DENSE_VECTOR,
    SPARSE_VECTOR,
    QdrantStore,
)


class FakeEmbeddings:
    def __init__(self, size: int = 3) -> None:
        self.size = size
        self.document_calls: list[list[str]] = []

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(texts)
        return [[float(len(text))] * self.size for text in texts]

    async def aembed_query(self, text: str) -> list[float]:
        return [float(len(text))] * self.size


class FakeClient:
    def __init__(
        self, *, exists: bool = False, points: list[Any] | None = None
    ) -> None:
        self.exists = exists
        self.points = points or []
        self.collections: list[dict[str, Any]] = []
        self.payload_indexes: list[tuple[str, Any]] = []
        self.upserts: list[list[Any]] = []
        self.queries: list[dict[str, Any]] = []
        self.retrieved: dict[str, Any] = {}

    async def collection_exists(self, name: str) -> bool:
        return self.exists

    async def create_collection(self, collection_name: str, **kwargs: Any) -> None:
        self.collections.append({"name": collection_name, **kwargs})

    async def create_payload_index(
        self, collection_name: str, field_name: str, field_schema: Any
    ) -> None:
        self.payload_indexes.append((field_name, field_schema))

    async def upsert(
        self, collection_name: str, points: list[Any], wait: bool = True
    ) -> None:
        self.upserts.append(list(points))

    async def retrieve(self, **kwargs: Any) -> list[Any]:
        self.retrieved = kwargs
        return list(self.points)

    async def query_points(self, **kwargs: Any) -> Any:
        self.queries.append(kwargs)
        return SimpleNamespace(points=self.points)


def build_store(client: FakeClient, *, sparse: bool = True) -> QdrantStore:
    return QdrantStore(
        client,  # type: ignore[arg-type]
        collection="chunks",
        embeddings=FakeEmbeddings(),  # type: ignore[arg-type]
        dense_size=3,
        sparse=sparse,
    )


def scored(score: float, content: str = "text", chunk_id: UUID | None = None) -> Any:
    return SimpleNamespace(
        id=str(chunk_id or uuid4()),
        score=score,
        payload={"content": content},
    )


def test_collection_is_created_with_named_dense_and_sparse_vectors() -> None:
    client = FakeClient(exists=False)

    asyncio.run(build_store(client)._ensure_collection())

    assert len(client.collections) == 1
    created = client.collections[0]
    assert created["name"] == "chunks"
    assert created["vectors_config"][DENSE_VECTOR].size == 3
    assert created["sparse_vectors_config"][SPARSE_VECTOR].modifier == (
        models.Modifier.IDF
    )
    assert client.payload_indexes == [("project_id", models.PayloadSchemaType.KEYWORD)]


def test_an_existing_collection_is_left_alone() -> None:
    client = FakeClient(exists=True)

    asyncio.run(build_store(client)._ensure_collection())

    assert client.collections == []
    assert client.payload_indexes == []


def test_upsert_batches_points_and_keeps_the_project_in_the_payload() -> None:
    client = FakeClient()
    project_id = uuid4()
    vectors = [
        ChunkVector(chunk_id=uuid4(), project_id=project_id, content=f"text {index}")
        for index in range(20)
    ]

    asyncio.run(build_store(client).upsert(vectors))

    assert len(client.upserts) == 2
    points = [point for batch in client.upserts for point in batch]
    assert len(points) == 20
    assert points[0].payload["project_id"] == str(project_id)
    assert points[0].vector[DENSE_VECTOR] == [6.0, 6.0, 6.0]
    assert points[0].vector[SPARSE_VECTOR].text == "text 0"


def test_upsert_without_sparse_stores_dense_vectors_only() -> None:
    client = FakeClient()

    asyncio.run(
        build_store(client, sparse=False).upsert(
            [ChunkVector(chunk_id=uuid4(), project_id=uuid4(), content="text")]
        )
    )

    assert list(client.upserts[0][0].vector) == [DENSE_VECTOR]


def test_dense_search_filters_by_project_and_keeps_cosine_scores() -> None:
    chunk_id = uuid4()
    client = FakeClient(points=[scored(0.83, "text", chunk_id)])
    project_id = uuid4()

    matches = asyncio.run(
        build_store(client).search(project_id=project_id, query="meaning", limit=4)
    )

    assert [match.chunk_id for match in matches] == [chunk_id]
    assert matches[0].score == pytest.approx(0.83)
    query = client.queries[0]
    assert query["limit"] == 4
    assert query["using"] == DENSE_VECTOR
    condition = query["query_filter"].must[0]
    assert condition.key == "project_id"
    assert condition.match.value == str(project_id)


def test_hybrid_search_asks_for_rrf_over_dense_and_bm25() -> None:
    client = FakeClient(points=[scored(0.016), scored(0.008)])
    store = build_store(client)

    matches = asyncio.run(
        store.search(project_id=uuid4(), query="meaning", mode=SearchMode.HYBRID)
    )

    query = client.queries[0]
    assert isinstance(query["query"], models.RrfQuery)
    assert query["query"].rrf.k == 60
    assert query["query"].rrf.weights == [0.5, 0.5]
    assert {prefetch.using for prefetch in query["prefetch"]} == {
        DENSE_VECTOR,
        SPARSE_VECTOR,
    }
    sparse_prefetch = next(
        prefetch for prefetch in query["prefetch"] if prefetch.using == SPARSE_VECTOR
    )
    assert sparse_prefetch.query.text == "meaning"
    assert matches[0].score == 1.0
    assert matches[1].score == pytest.approx(0.5)


def test_hybrid_search_honours_the_requested_weight() -> None:
    client = FakeClient(points=[scored(0.02)])
    store = QdrantStore(
        client,  # type: ignore[arg-type]
        collection="chunks",
        embeddings=FakeEmbeddings(),  # type: ignore[arg-type]
        dense_size=3,
        dense_weight=0.25,
        candidates=50,
    )

    asyncio.run(
        store.search(
            project_id=uuid4(), query="meaning", limit=5, mode=SearchMode.HYBRID
        )
    )

    query = client.queries[0]
    assert query["query"].rrf.weights == [0.25, 0.75]
    assert [prefetch.limit for prefetch in query["prefetch"]] == [50, 50]


def test_a_request_weight_overrides_the_store_balance() -> None:
    client = FakeClient(points=[scored(0.02)])
    store = build_store(client)

    asyncio.run(
        store.search(
            project_id=uuid4(),
            query="meaning",
            mode=SearchMode.HYBRID,
            hybrid_weight=1.0,
        )
    )

    assert client.queries[0]["query"].rrf.weights == [1.0, 0.0]


def test_hybrid_search_falls_back_to_dense_without_sparse_vectors() -> None:
    client = FakeClient(points=[scored(0.5)])

    asyncio.run(
        build_store(client, sparse=False).search(
            project_id=uuid4(), query="meaning", mode=SearchMode.HYBRID
        )
    )

    assert "prefetch" not in client.queries[0]
    assert client.queries[0]["using"] == DENSE_VECTOR


def test_a_point_without_content_maps_to_an_empty_string() -> None:
    point = SimpleNamespace(id=str(uuid4()), score=0.4, payload=None)
    client = FakeClient(points=[point])

    matches = asyncio.run(build_store(client).search(project_id=uuid4(), query="x"))

    assert matches[0].content == ""


def test_the_factory_passes_the_token_and_the_configured_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.config.settings import Settings
    from app.infrastructure.vector_db import factory

    captured: dict[str, Any] = {}

    async def fake_connect(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "app.infrastructure.vector_db.providers.qdrant.QdrantStore.connect",
        fake_connect,
    )

    settings = Settings(
        vector_store_backend="qdrant",
        qdrant_url="http://127.0.0.1:6333",
        qdrant_api_key="s3cr3t-token",
        embeddings_dimension=768,
    )
    asyncio.run(
        factory.build_vector_store(
            engine=None,  # type: ignore[arg-type]
            embeddings=FakeEmbeddings(),  # type: ignore[arg-type]
            settings=settings,
        )
    )

    assert captured["api_key"] == "s3cr3t-token"
    assert captured["dense_size"] == 768
    assert captured["url"] == "http://127.0.0.1:6333"


def test_the_factory_defaults_the_width_to_the_minilm_size() -> None:
    from app.config.settings import Settings
    from app.infrastructure.vector_db import factory

    settings = Settings(
        vector_store_backend="qdrant", qdrant_url="http://127.0.0.1:6333"
    )

    assert settings.qdrant_api_key is None
    assert factory.DEFAULT_DENSE_SIZE == 384


def test_score_dense_recomputes_cosine_for_the_requested_points() -> None:
    client = FakeClient()
    near, far = uuid4(), uuid4()
    client.points = [
        SimpleNamespace(id=str(near), vector={DENSE_VECTOR: [2.0, 2.0, 2.0]}),
        SimpleNamespace(id=str(far), vector={DENSE_VECTOR: [0.0, -1.0, 0.0]}),
    ]

    scores = asyncio.run(
        build_store(client).score_dense(
            project_id=uuid4(), query="ab", chunk_ids=[near, far]
        )
    )

    assert scores[near] == pytest.approx(1.0)
    assert scores[far] == 0.0
    assert client.retrieved["ids"] == [str(near), str(far)]
    assert client.retrieved["with_vectors"] == [DENSE_VECTOR]


def test_score_dense_skips_the_client_without_chunk_ids() -> None:
    client = FakeClient()

    scores = asyncio.run(
        build_store(client).score_dense(project_id=uuid4(), query="q", chunk_ids=[])
    )

    assert scores == {}
    assert client.retrieved == {}
