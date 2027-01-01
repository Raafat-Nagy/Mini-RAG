from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.conversations.models import Conversation, Exchange


class ConversationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, conversation_id: UUID) -> Conversation | None:
        return await self._session.get(Conversation, conversation_id)

    async def list_for_project(
        self, project_id: UUID, *, limit: int, offset: int
    ) -> tuple[list[Conversation], int]:
        """Return the conversations with the latest answers first."""
        in_project = Conversation.project_id == project_id
        total = await self._session.scalar(
            select(func.count(Conversation.id)).where(in_project)
        )
        rows = await self._session.scalars(
            select(Conversation)
            .where(in_project)
            .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(rows), total or 0

    async def rename(self, conversation: Conversation, title: str) -> None:
        conversation.title = title
        await self._session.flush()

    async def delete(self, conversation: Conversation) -> None:
        await self._session.delete(conversation)
        await self._session.flush()

    async def get_exchange(self, exchange_id: UUID) -> Exchange | None:
        return await self._session.get(Exchange, exchange_id)

    async def list_exchanges(
        self, conversation_id: UUID, *, limit: int, offset: int = 0
    ) -> tuple[list[Exchange], int]:
        """Return the exchanges of a conversation, newest first."""
        in_conversation = Exchange.conversation_id == conversation_id
        total = await self._session.scalar(
            select(func.count(Exchange.id)).where(in_conversation)
        )
        rows = await self._session.scalars(
            select(Exchange)
            .where(in_conversation)
            .order_by(Exchange.created_at.desc(), Exchange.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(rows), total or 0

    async def save(self, exchange: Exchange, *, new: Conversation | None) -> bool:
        """Save an answer, with its conversation when it is a new one.

        Return False and save nothing when the id is already used, or when the
        conversation or the project was deleted in the meantime.
        """
        try:
            async with self._session.begin_nested():
                if new is not None:
                    self._session.add(new)
                    await self._session.flush()
                self._session.add(exchange)
                await self._session.flush()
                await self._session.execute(
                    update(Conversation)
                    .where(Conversation.id == exchange.conversation_id)
                    .values(updated_at=func.now())
                )
        except IntegrityError:
            return False
        return True
