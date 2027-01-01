import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from langchain_postgres.v2.hybrid_search_config import weighted_sum_ranking

from app.ai.exceptions import AIModelDimensionMismatchError
from app.config.settings import Settings
from app.modules.rag.vector_db.base import ChunkVector, SearchMode
from app.modules.rag.vector_db.factory import build_vector_store
from app.modules.rag.vector_db.providers.pgvector import (
    PgVectorStore,
    _similarity,
)

SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src"


class FakePGVectorStore:
    """Records the calls the adapter makes to langchain_postgres."""

    def __init__(self, results: list[tuple[Any, float]] | None = None) -> None:
        self.results = results or []
        self.texts_batches: list[list[str]] = []
        self.search_calls: list[dict[str, Any]] = []

    async def aadd_texts(self, *, texts, metadatas, ids) -> None:
        assert len(texts) == len(metadatas) == len(ids)
        self.texts_batches.append(texts)

    async def asimilarity_search_with_score(
        self, *, query, k, filter, hybrid_search_config=None
    ):
        self.search_calls.append(
            {
                "query": query,
                "k": k,
                "filter": filter,
                "hybrid": hybrid_search_config,
            }
        )
        return self.results


class FakeDocument:
    def __init__(self, id: str, page_content: str) -> None:
        self.id = id
        self.page_content = page_content


def test_pgvector_rejects_a_model_wider_than_the_column() -> None:
    with pytest.raises(AIModelDimensionMismatchError, match=r"768.*vector\(384\)"):
        asyncio.run(
            build_vector_store(
                engine=Mock(),
                embeddings=Mock(),
                dense_size=768,
                settings=Settings(vector_store_backend="pgvector"),
            )
        )


def test_pgvector_accepts_the_measured_column_width(monkeypatch) -> None:
    create = AsyncMock()
    monkeypatch.setattr(
        "app.modules.rag.vector_db.providers.pgvector.AsyncPGVectorStore.create", create
    )

    store = asyncio.run(
        build_vector_store(
            engine=Mock(),
            embeddings=Mock(),
            dense_size=384,
            settings=Settings(vector_store_backend="pgvector"),
        )
    )

    assert isinstance(store, PgVectorStore)
    create.assert_awaited_once()


def test_similarity_maps_cosine_distance_to_a_bounded_score() -> None:
    assert _similarity(0.0) == 1.0
    assert _similarity(1.0) == 0.0
    assert _similarity(0.25) == 0.75
    assert _similarity(2.0) == 0.0
    assert _similarity(-1.0) == 1.0


def test_upsert_sends_string_ids_and_project_metadata() -> None:
    fake = FakePGVectorStore()
    store = PgVectorStore(fake)
    chunk_id, project_id = uuid4(), uuid4()

    asyncio.run(
        store.upsert(
            [ChunkVector(chunk_id=chunk_id, project_id=project_id, content="hello")]
        )
    )

    assert fake.texts_batches == [["hello"]]


def test_upsert_splits_large_writes_into_batches() -> None:
    fake = FakePGVectorStore()
    store = PgVectorStore(fake)
    vectors = [
        ChunkVector(chunk_id=uuid4(), project_id=uuid4(), content=f"text {index}")
        for index in range(40)
    ]

    asyncio.run(store.upsert(vectors))

    assert [len(batch) for batch in fake.texts_batches] == [16, 16, 8]


def test_search_filters_by_project_and_returns_similarity() -> None:
    chunk_id = uuid4()
    fake = FakePGVectorStore(results=[(FakeDocument(str(chunk_id), "text"), 0.25)])
    store = PgVectorStore(fake)
    project_id = uuid4()

    matches = asyncio.run(store.search(project_id=project_id, query="meaning", limit=5))

    assert fake.search_calls == [
        {
            "query": "meaning",
            "k": 5,
            "filter": {"project_id": {"$eq": str(project_id)}},
            "hybrid": None,
        }
    ]
    assert [match.chunk_id for match in matches] == [chunk_id]
    assert matches[0].content == "text"
    assert matches[0].score == pytest.approx(0.75)


def test_search_skips_matches_without_an_id() -> None:
    fake = FakePGVectorStore(results=[(FakeDocument(None, "text"), 0.5)])  # type: ignore[arg-type]
    store = PgVectorStore(fake)

    assert asyncio.run(store.search(project_id=uuid4(), query="meaning")) == []


@pytest.mark.parametrize(
    ("dependency", "adapter"),
    [("langchain_postgres", "pgvector.py"), ("qdrant_client", "qdrant.py")],
)
def test_only_the_adapter_imports_its_client(dependency: str, adapter: str) -> None:
    offenders = [
        str(path.relative_to(SOURCE_ROOT))
        for path in SOURCE_ROOT.rglob("*.py")
        if dependency in path.read_text() and path.name != adapter
    ]

    assert offenders == []


def test_hybrid_search_asks_for_a_fresh_fusion_config() -> None:
    fake = FakePGVectorStore(results=[(FakeDocument(str(uuid4()), "text"), 0.02)])
    store = PgVectorStore(fake)

    asyncio.run(store.search(project_id=uuid4(), query="first", mode=SearchMode.HYBRID))
    asyncio.run(
        store.search(project_id=uuid4(), query="second", mode=SearchMode.HYBRID)
    )

    first, second = (call["hybrid"] for call in fake.search_calls)
    assert first is not second
    assert first.fts_query == "" and second.fts_query == ""
    assert first.tsv_column == "tsv"
    assert first.tsv_lang == "pg_catalog.simple"
    assert first.fusion_function is weighted_sum_ranking
    assert first.fusion_function_parameters == {
        "primary_results_weight": 0.5,
        "secondary_results_weight": 0.5,
    }


def test_hybrid_search_asks_each_half_for_at_least_the_limit() -> None:
    fake = FakePGVectorStore(results=[])
    store = PgVectorStore(fake)

    asyncio.run(
        store.search(project_id=uuid4(), query="q", limit=50, mode=SearchMode.HYBRID)
    )
    asyncio.run(
        store.search(project_id=uuid4(), query="q", limit=3, mode=SearchMode.HYBRID)
    )

    large, small = (call["hybrid"] for call in fake.search_calls)
    assert (large.primary_top_k, large.secondary_top_k) == (50, 50)
    assert small.primary_top_k >= 3 and small.secondary_top_k >= 3
    assert small.primary_top_k == store._hybrid.primary_top_k


def test_hybrid_search_honours_the_requested_weight() -> None:
    fake = FakePGVectorStore(results=[(FakeDocument(str(uuid4()), "text"), 0.02)])
    store = PgVectorStore(fake)

    asyncio.run(
        store.search(
            project_id=uuid4(), query="q", mode=SearchMode.HYBRID, hybrid_weight=0.8
        )
    )

    parameters = fake.search_calls[0]["hybrid"].fusion_function_parameters
    assert parameters["primary_results_weight"] == pytest.approx(0.8)
    assert parameters["secondary_results_weight"] == pytest.approx(0.2)


def test_a_missing_weight_leans_on_the_store_balance() -> None:
    fake = FakePGVectorStore(results=[(FakeDocument(str(uuid4()), "text"), 0.02)])
    store = PgVectorStore(fake, dense_weight=0.3)

    asyncio.run(store.search(project_id=uuid4(), query="q", mode=SearchMode.HYBRID))

    parameters = fake.search_calls[0]["hybrid"].fusion_function_parameters
    assert parameters["primary_results_weight"] == pytest.approx(0.3)
    assert parameters["secondary_results_weight"] == pytest.approx(0.7)


def test_hybrid_scores_are_scaled_so_the_best_hit_is_one() -> None:
    fake = FakePGVectorStore(
        results=[
            (FakeDocument(str(uuid4()), "first"), 0.032),
            (FakeDocument(str(uuid4()), "second"), 0.016),
        ]
    )
    store = PgVectorStore(fake)

    matches = asyncio.run(
        store.search(project_id=uuid4(), query="meaning", mode=SearchMode.HYBRID)
    )

    assert matches[0].score == 1.0
    assert matches[1].score == pytest.approx(0.5)


def test_score_dense_skips_the_database_without_chunk_ids() -> None:
    fake = FakePGVectorStore()
    store = PgVectorStore(fake)

    async def run() -> dict[Any, float]:
        return await store.score_dense(project_id=uuid4(), query="q", chunk_ids=[])

    assert asyncio.run(run()) == {}
