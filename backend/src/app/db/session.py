import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import lru_cache
from inspect import isawaitable

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.exceptions.infrastructure import DatabaseNotConfiguredError

logger = logging.getLogger(__name__)
_AFTER_COMMIT = "after_commit_callbacks"
_AFTER_ROLLBACK = "after_rollback_callbacks"


def register_transaction_callbacks(
    session: AsyncSession,
    *,
    after_commit: Callable[[], Awaitable[None] | None] | None = None,
    after_rollback: Callable[[], None] | None = None,
) -> None:
    if after_commit is not None:
        session.info.setdefault(_AFTER_COMMIT, []).append(after_commit)
    if after_rollback is not None:
        session.info.setdefault(_AFTER_ROLLBACK, []).append(after_rollback)


async def _run_transaction_callbacks(
    session: AsyncSession, key: str, *, reverse: bool = False
) -> None:
    callbacks = getattr(session, "info", {}).pop(key, [])
    for callback in reversed(callbacks) if reverse else callbacks:
        try:
            result = callback()
            if isawaitable(result):
                await result
        except Exception:
            logger.exception("A deferred transaction callback failed.")


@lru_cache(maxsize=1)
def get_engine(database_url: str):
    """Create one async engine per configured database URL."""
    return create_async_engine(
        database_url,
        pool_pre_ping=True,
        connect_args={
            "server_settings": {
                "timezone": "UTC",
                # The HNSW index is shared by all projects and filtered afterwards.
                # Without this, a search stops before it finds enough of its own
                # project's chunks. Needs pgvector 0.8 or later.
                "hnsw.iterative_scan": "strict_order",
            }
        },
    )


@lru_cache(maxsize=1)
def get_session_factory(database_url: str) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(database_url), expire_on_commit=False)


async def release_connection(session: AsyncSession) -> None:
    """End a read-only transaction so its connection returns to the pool.

    Call it before waiting on a model or on a second connection: requests that keep
    one while waiting can exhaust the pool and block each other. The session opens a
    new transaction on its next query. Do not call it after a write, which it would
    commit early.
    """
    await session.commit()


@asynccontextmanager
async def session_scope(database_url: str | None) -> AsyncGenerator[AsyncSession, None]:
    """Run one unit of work, including deferred cleanup, in a transaction."""
    if not database_url:
        raise DatabaseNotConfiguredError()

    session_factory = get_session_factory(database_url)
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except BaseException:
            try:
                await session.rollback()
            finally:
                await _run_transaction_callbacks(session, _AFTER_ROLLBACK, reverse=True)
                getattr(session, "info", {}).pop(_AFTER_COMMIT, None)
            raise
        else:
            await _run_transaction_callbacks(session, _AFTER_COMMIT)
            getattr(session, "info", {}).pop(_AFTER_ROLLBACK, None)
