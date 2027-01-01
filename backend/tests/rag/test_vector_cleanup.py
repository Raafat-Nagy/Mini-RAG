"""Vectors leave Qdrant only after the deleting transaction commits."""

import asyncio
import logging
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest

pytest.importorskip("qdrant_client")

from qdrant_client import AsyncQdrantClient, models
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import Settings
from app.db import session as db_session
from app.modules.rag.vector_db.cleanup import VectorCleanup

CLIENT = "app.modules.rag.vector_db.providers.qdrant.AsyncQdrantClient"
COLLECTION = "chunks"
PROJECT_ID, OTHER_PROJECT_ID = uuid4(), uuid4()
FIRST, SECOND, OTHER = uuid4(), uuid4(), uuid4()


def qdrant_settings() -> Settings:
    return Settings(
        vector_store_backend="qdrant",
        qdrant_url="http://127.0.0.1:6333",
        qdrant_collection=COLLECTION,
    )


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> AsyncSession:
    """A real session whose empty transaction never opens a connection."""
    session = AsyncSession()
    monkeypatch.setattr(db_session, "get_session_factory", lambda _: lambda: session)
    return session


async def in_memory_client() -> tuple[AsyncQdrantClient, AsyncMock]:
    client = AsyncQdrantClient(":memory:")
    await client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    await client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(
                id=str(chunk_id),
                vector=[1.0, 0.0],
                payload={"project_id": str(project_id)},
            )
            for chunk_id, project_id in (
                (FIRST, PROJECT_ID),
                (SECOND, PROJECT_ID),
                (OTHER, OTHER_PROJECT_ID),
            )
        ],
    )
    # Keep the in-memory data readable after the cleanup closes its client.
    close = AsyncMock()
    client.close = close  # type: ignore[method-assign]
    return client, close


async def stored_ids(client: AsyncQdrantClient) -> set[UUID]:
    points, _ = await client.scroll(COLLECTION)
    return {UUID(str(point.id)) for point in points}


@pytest.mark.parametrize(
    ("schedule", "remaining"),
    [
        (
            lambda cleanup: cleanup.delete_chunks(PROJECT_ID, [FIRST]),
            {SECOND, OTHER},
        ),
        (lambda cleanup: cleanup.delete_project(PROJECT_ID), {OTHER}),
    ],
)
def test_vectors_are_deleted_after_the_commit(
    monkeypatch: pytest.MonkeyPatch,
    session: AsyncSession,
    schedule: Callable[[VectorCleanup], None],
    remaining: set[UUID],
) -> None:
    async def run() -> None:
        client, close = await in_memory_client()
        monkeypatch.setattr(CLIENT, lambda **_: client)

        async with db_session.session_scope("test"):
            schedule(VectorCleanup(session, qdrant_settings()))
            assert await stored_ids(client) == {FIRST, SECOND, OTHER}

        assert await stored_ids(client) == remaining
        close.assert_awaited_once()

    asyncio.run(run())


def test_a_rollback_keeps_the_vectors(
    monkeypatch: pytest.MonkeyPatch, session: AsyncSession
) -> None:
    connect = Mock()
    monkeypatch.setattr(CLIENT, connect)

    async def run() -> None:
        async with db_session.session_scope("test"):
            VectorCleanup(session, qdrant_settings()).delete_project(PROJECT_ID)
            raise RuntimeError("rollback")

    with pytest.raises(RuntimeError, match="rollback"):
        asyncio.run(run())

    connect.assert_not_called()


def test_a_qdrant_failure_is_logged_without_failing_the_request(
    monkeypatch: pytest.MonkeyPatch,
    session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = AsyncMock()
    client.collection_exists.side_effect = ConnectionError("qdrant is down")
    monkeypatch.setattr(CLIENT, lambda **_: client)

    async def run() -> None:
        async with db_session.session_scope("test"):
            VectorCleanup(session, qdrant_settings()).delete_project(PROJECT_ID)

    with caplog.at_level(logging.ERROR):
        asyncio.run(run())

    assert f"project_id={PROJECT_ID}" in caplog.text
    client.close.assert_awaited_once()


def test_a_missing_collection_is_not_an_error(
    monkeypatch: pytest.MonkeyPatch,
    session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = AsyncMock()
    client.collection_exists.return_value = False
    monkeypatch.setattr(CLIENT, lambda **_: client)

    async def run() -> None:
        async with db_session.session_scope("test"):
            VectorCleanup(session, qdrant_settings()).delete_project(PROJECT_ID)

    asyncio.run(run())

    client.delete.assert_not_awaited()
    assert not caplog.records


@pytest.mark.parametrize(
    ("settings", "chunk_ids"),
    [
        ({"vector_store_backend": "pgvector"}, [FIRST]),
        ({"vector_store_backend": "qdrant", "qdrant_url": "http://q"}, []),
    ],
)
def test_nothing_is_scheduled_without_vectors_to_delete(
    settings: dict[str, Any], chunk_ids: list[UUID]
) -> None:
    session = AsyncSession()

    VectorCleanup(session, Settings(**settings)).delete_chunks(PROJECT_ID, chunk_ids)

    assert not session.info
