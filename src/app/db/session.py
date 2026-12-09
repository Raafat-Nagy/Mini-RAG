import logging
from collections.abc import AsyncIterator, Callable
from functools import lru_cache

from fastapi import Depends
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config.settings import Settings, get_settings
from app.exceptions.infrastructure import DatabaseNotConfiguredError

logger = logging.getLogger(__name__)
_AFTER_COMMIT = "after_commit_callbacks"
_AFTER_ROLLBACK = "after_rollback_callbacks"


def register_transaction_callbacks(
    session: AsyncSession,
    *,
    after_commit: Callable[[], None] | None = None,
    after_rollback: Callable[[], None] | None = None,
) -> None:
    if after_commit is not None:
        session.info.setdefault(_AFTER_COMMIT, []).append(after_commit)
    if after_rollback is not None:
        session.info.setdefault(_AFTER_ROLLBACK, []).append(after_rollback)


def _run_transaction_callbacks(
    session: AsyncSession, key: str, *, reverse: bool = False
) -> None:
    callbacks = getattr(session, "info", {}).pop(key, [])
    for callback in reversed(callbacks) if reverse else callbacks:
        try:
            callback()
        except Exception:
            logger.exception("A deferred transaction callback failed.")


@lru_cache(maxsize=1)
def get_engine(database_url: str):
    """Create one async engine per configured database URL."""
    return create_async_engine(
        database_url,
        pool_pre_ping=True,
        connect_args={"server_settings": {"timezone": "UTC"}},
    )


@lru_cache(maxsize=1)
def get_session_factory(database_url: str) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(database_url), expire_on_commit=False)


async def get_db_session(
    settings: Settings = Depends(get_settings),
) -> AsyncIterator[AsyncSession]:
    if not settings.database_url:
        raise DatabaseNotConfiguredError()

    session_factory = get_session_factory(settings.database_url)
    async with session_factory() as session:
        try:
            async with session.begin():
                yield session
        except BaseException:
            _run_transaction_callbacks(session, _AFTER_ROLLBACK, reverse=True)
            getattr(session, "info", {}).pop(_AFTER_COMMIT, None)
            raise
        else:
            _run_transaction_callbacks(session, _AFTER_COMMIT)
            getattr(session, "info", {}).pop(_AFTER_ROLLBACK, None)
