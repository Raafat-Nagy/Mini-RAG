"""HTTP dependencies shared by the routers."""

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import Settings, get_settings
from app.db.session import session_scope

SettingsDep = Annotated[Settings, Depends(get_settings)]


async def get_db_session(settings: SettingsDep) -> AsyncIterator[AsyncSession]:
    async with session_scope(settings.database_url) as session:
        yield session


def require_debug(settings: SettingsDep) -> None:
    if not settings.debug:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")


DbSessionDep = Annotated[AsyncSession, Depends(get_db_session, scope="function")]
RequireDebugDep = Annotated[None, Depends(require_debug)]
