from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends

from app.api.deps import DbSessionDep, SettingsDep
from app.db.session import session_scope
from app.modules.conversations.chat import ConversationScope
from app.modules.conversations.repository import ConversationRepository
from app.modules.conversations.service import ConversationService
from app.modules.projects.public import ProjectAccess


def get_conversation_service(session: DbSessionDep) -> ConversationService:
    return ConversationService(ConversationRepository(session), ProjectAccess(session))


ConversationServiceDep = Annotated[
    ConversationService, Depends(get_conversation_service)
]


def get_conversation_scope(settings: SettingsDep) -> ConversationScope:
    @asynccontextmanager
    async def scope() -> AsyncIterator[ConversationService]:
        async with session_scope(settings.database_url) as session:
            yield get_conversation_service(session)

    return scope


ConversationScopeDep = Annotated[ConversationScope, Depends(get_conversation_scope)]
