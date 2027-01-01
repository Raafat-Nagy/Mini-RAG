"""The qdrant provider is optional, so these tests skip without its extra."""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest

pytest.importorskip("qdrant_client")

from qdrant_client import AsyncQdrantClient, models
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.exceptions import AIModelDimensionMismatchError
from app.ai.model_runtime import ModelRuntime
from app.config.settings import Settings
from app.modules.rag.deps import get_embedding_service, get_vector_store
from app.modules.rag.exceptions import VectorStoreUnreachableError
from app.modules.rag.vector_db.base import ChunkVector, SearchMode
from app.modules.rag.vector_db.providers.qdrant import (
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

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text))] * self.size

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


class FakeClient:
    def __init__(self, *, vectors: Any = None, points: list[Any] | None = None) -> None:
        self.vectors = vectors
        self.points = points or []
        self.collections: list[dict[str, Any]] = []
        self.payload_indexes: list[tuple[str, Any]] = []
        self.upserts: list[list[Any]] = []
        self.deletes: list[dict[str, Any]] = []
        self.queries: list[dict[str, Any]] = []
        self.retrieved: dict[str, Any] = {}

    async def collection_exists(self, name: str) -> bool:
        return self.vectors is not None

    async def get_collection(self, name: str) -> Any:
        return Mock(**{"config.params.vectors": self.vectors})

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

    async def scroll(self, **kwargs: Any) -> tuple[list[Any], None]:
        return list(self.points), None

    async def delete(self, **kwargs: Any) -> None:
        self.deletes.append(kwargs)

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
    client = FakeClient()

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
    client = FakeClient(
        vectors={
            DENSE_VECTOR: models.VectorParams(size=3, distance=models.Distance.COSINE)
        }
    )

    asyncio.run(build_store(client)._ensure_collection())

    assert client.collections == []
    assert client.payload_indexes == []


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        (
            {
                DENSE_VECTOR: models.VectorParams(
                    size=768, distance=models.Distance.COSINE
                )
            },
            "3 values.*expects 768",
        ),
        ({}, "no named 'dense' vector"),
        (
            models.VectorParams(size=3, distance=models.Distance.COSINE),
            "no named 'dense' vector",
        ),
    ],
)
def test_incompatible_collections_are_rejected_without_recreating_them(
    vectors: Any, message: str
) -> None:
    client = FakeClient(vectors=vectors)

    with pytest.raises(AIModelDimensionMismatchError, match=message):
        asyncio.run(build_store(client)._ensure_collection())

    assert client.collections == []
    assert client.payload_indexes == []
    assert client.upserts == []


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


def test_existing_ids_reads_every_page_of_the_project_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.modules.rag.vector_db.providers.qdrant.SCROLL_PAGE_SIZE", 2
    )
    project_id = uuid4()
    expected = {uuid4() for _ in range(5)}

    async def run() -> set[UUID]:
        client = AsyncQdrantClient(":memory:")
        store = QdrantStore(
            client,
            collection="chunks",
            embeddings=FakeEmbeddings(),  # type: ignore[arg-type]
            dense_size=3,
            sparse=False,
        )
        await store._ensure_collection()
        await store.upsert(
            [
                ChunkVector(chunk_id=chunk_id, project_id=project_id, content="a")
                for chunk_id in expected
            ]
            + [ChunkVector(chunk_id=uuid4(), project_id=uuid4(), content="b")]
        )
        ids = await store.existing_ids(project_id=project_id)
        await client.close()
        return ids

    assert asyncio.run(run()) == expected


@pytest.mark.parametrize("keep_current", [True, False])
def test_delete_stale_removes_only_old_vectors_of_the_project(
    keep_current: bool,
) -> None:
    """Runs on qdrant-client's in-memory engine, so the filter is evaluated."""
    project_id, other_project_id = uuid4(), uuid4()
    current, stale, other = uuid4(), uuid4(), uuid4()

    async def run() -> set[str]:
        client = AsyncQdrantClient(":memory:")
        store = QdrantStore(
            client,
            collection="chunks",
            embeddings=FakeEmbeddings(),  # type: ignore[arg-type]
            dense_size=3,
            sparse=False,
        )
        await store._ensure_collection()
        await store.upsert(
            [
                ChunkVector(chunk_id=current, project_id=project_id, content="a"),
                ChunkVector(chunk_id=stale, project_id=project_id, content="b"),
                ChunkVector(chunk_id=other, project_id=other_project_id, content="c"),
            ]
        )
        await store.delete_stale(
            project_id=project_id, keep=[current] if keep_current else []
        )
        points, _ = await client.scroll("chunks")
        await client.close()
        return {str(point.id) for point in points}

    expected = {str(current), str(other)} if keep_current else {str(other)}
    assert asyncio.run(run()) == expected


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


@pytest.mark.parametrize(
    ("text", "language", "sent"),
    [
        ("How do I cancel?", "english", "How do I cancel?"),
        (
            "\u0625\u0644\u063a\u0627\u0621 \u0627\u0644\u0628\u0627\u0642\u0629",
            "arabic",
            "\u0627\u0644\u063a\u0627\u0621 \u0627\u0644\u0628\u0627\u0642\u0647",
        ),
        ("\u0645\u064f\u062f\u0651\u0629 PDF", "arabic", "\u0645\u062f\u0647 PDF"),
        ("2024", "english", "2024"),
    ],
)
def test_chunks_and_queries_reach_bm25_in_the_same_form(
    text: str, language: str, sent: str
) -> None:
    client = FakeClient()
    store = build_store(client)

    chunk = ChunkVector(chunk_id=uuid4(), project_id=uuid4(), content=text)
    asyncio.run(store.upsert([chunk]))
    asyncio.run(store.search(project_id=uuid4(), query=text, mode=SearchMode.HYBRID))

    point = client.upserts[0][0]
    query = client.queries[0]["prefetch"][1].query
    assert point.vector[SPARSE_VECTOR] == query
    assert query.text == sent
    assert query.options == {"language": language}
    # The stored excerpt stays as written.
    assert point.payload["content"] == text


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


@pytest.mark.parametrize("expected_size", [None, 768])
def test_qdrant_indexes_chunks_at_the_measured_width(
    monkeypatch: pytest.MonkeyPatch,
    expected_size: int | None,
) -> None:
    client = FakeClient()
    connect = Mock(return_value=client)
    monkeypatch.setattr(
        "app.modules.rag.vector_db.providers.qdrant.AsyncQdrantClient", connect
    )
    settings = Settings(
        database_url="postgresql+asyncpg:///test",
        vector_store_backend="qdrant",
        qdrant_url="http://127.0.0.1:6333",
        qdrant_api_key="s3cr3t-token",
        embeddings_dimension=expected_size,
    )
    runtime = ModelRuntime(settings)
    embeddings = Mock(wraps=FakeEmbeddings(size=768))
    runtime._embeddings = embeddings
    request = Mock()
    request.app.state = SimpleNamespace()

    session = AsyncMock(spec=AsyncSession)
    store = asyncio.run(get_vector_store(request, runtime, settings, session))
    assert asyncio.run(get_vector_store(request, runtime, settings, session)) is store
    project_id = uuid4()
    session.scalar.return_value = Mock(id=project_id)
    session.execute.return_value = [(uuid4(), project_id, "a chunk")]
    service = get_embedding_service(session, store)
    assert asyncio.run(service.build_for_project(project_id, uuid4())).chunks == 1

    embeddings.embed_query.assert_called_once_with("dimension probe")
    assert connect.call_args.kwargs["api_key"] == "s3cr3t-token"
    assert connect.call_args.kwargs["url"] == settings.qdrant_url
    assert client.collections[0]["vectors_config"][DENSE_VECTOR].size == 768
    assert len(client.upserts[0][0].vector[DENSE_VECTOR]) == 768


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


def test_a_stopped_server_is_named() -> None:
    connecting = QdrantStore.connect(
        url="http://127.0.0.1:1",
        collection="chunks",
        embeddings=FakeEmbeddings(),  # type: ignore[arg-type]
        dense_size=3,
    )

    with pytest.raises(VectorStoreUnreachableError):
        asyncio.run(connecting)


def test_a_server_that_stops_later_is_named_in_a_search() -> None:
    client = AsyncQdrantClient(url="http://127.0.0.1:1", check_compatibility=False)
    store = QdrantStore(
        client,
        collection="chunks",
        embeddings=FakeEmbeddings(),  # type: ignore[arg-type]
        dense_size=3,
    )

    with pytest.raises(VectorStoreUnreachableError):
        asyncio.run(store.search(project_id=uuid4(), query="q"))
    with pytest.raises(VectorStoreUnreachableError):
        asyncio.run(
            store.score_dense(project_id=uuid4(), query="q", chunk_ids=[uuid4()])
        )
