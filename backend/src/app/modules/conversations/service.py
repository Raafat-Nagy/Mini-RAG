"""Saved conversations: their questions, answers and history."""

from uuid import UUID, uuid4

from app.modules.conversations.exceptions import (
    ConversationNotFoundError,
    ExchangeConflictError,
)
from app.modules.conversations.models import Conversation, Exchange
from app.modules.conversations.repository import ConversationRepository
from app.modules.conversations.schemas import (
    ChatRequest,
    ConversationData,
    ExchangeData,
)
from app.modules.projects.public import ProjectAccess, ProjectNotFoundError
from app.modules.rag.public import ChatTurn, RagData, RagRequest
from app.pagination import PaginatedData

# Enough to resolve a follow-up question.
HISTORY_EXCHANGES = 3
MAX_TURN_LENGTH = 8000
# A title comes from the first question; the user can write a longer one.
TITLE_LENGTH = 100


class ConversationService:
    def __init__(
        self, conversations: ConversationRepository, projects: ProjectAccess
    ) -> None:
        self._conversations = conversations
        self._projects = projects

    async def prepare(
        self, project_id: UUID, owner_id: UUID, payload: ChatRequest
    ) -> RagRequest | ExchangeData:
        """Add the conversation to a question, or return the answer it already has."""
        await self._projects.require_owner(project_id, owner_id)
        if saved := await self._saved(project_id, payload):
            return saved

        history: list[ChatTurn] = []
        if payload.conversation_id is not None:
            await self._require(payload.conversation_id, project_id)
            history = await self._history(payload.conversation_id)
        return RagRequest(
            message=payload.message,
            limit=payload.limit,
            mode=payload.mode,
            history=history,
        )

    async def save(
        self, project_id: UUID, owner_id: UUID, payload: ChatRequest, reply: RagData
    ) -> ExchangeData:
        new = None
        if payload.conversation_id is None:
            new = Conversation(
                id=uuid4(), project_id=project_id, title=_title(payload.message)
            )
        exchange = Exchange(
            id=payload.id,
            conversation_id=new.id if new else payload.conversation_id,
            question=payload.message,
            answer=reply.answer,
            sources=[source.model_dump(mode="json") for source in reply.sources],
            model=reply.model,
            usage=reply.usage.model_dump() if reply.usage else None,
        )
        if await self._conversations.save(exchange, new=new):
            return ExchangeData.model_validate(exchange)

        # The same request may have finished first; otherwise something was deleted.
        if saved := await self._saved(project_id, payload):
            return saved
        await self._projects.require_owner(project_id, owner_id)
        raise ConversationNotFoundError()

    async def list_for_project(
        self, project_id: UUID, owner_id: UUID, *, limit: int, offset: int
    ) -> PaginatedData[ConversationData]:
        await self._projects.require_owner(project_id, owner_id)
        rows, total = await self._conversations.list_for_project(
            project_id, limit=limit, offset=offset
        )
        return PaginatedData(
            items=[ConversationData.model_validate(row) for row in rows],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def list_exchanges(
        self, conversation_id: UUID, owner_id: UUID, *, limit: int, offset: int
    ) -> PaginatedData[ExchangeData]:
        await self._require_owned(conversation_id, owner_id)
        rows, total = await self._conversations.list_exchanges(
            conversation_id, limit=limit, offset=offset
        )
        return PaginatedData(
            items=[ExchangeData.model_validate(row) for row in rows],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def rename(
        self, conversation_id: UUID, owner_id: UUID, title: str
    ) -> ConversationData:
        conversation = await self._require_owned(conversation_id, owner_id)
        await self._conversations.rename(conversation, title)
        return ConversationData.model_validate(conversation)

    async def delete(self, conversation_id: UUID, owner_id: UUID) -> None:
        conversation = await self._require_owned(conversation_id, owner_id)
        await self._conversations.delete(conversation)

    async def _saved(
        self, project_id: UUID, payload: ChatRequest
    ) -> ExchangeData | None:
        """Return the answer of a request that was sent before."""
        exchange = await self._conversations.get_exchange(payload.id)
        if exchange is None:
            return None
        conversation = await self._conversations.get(exchange.conversation_id)
        if (
            conversation is None
            or conversation.project_id != project_id
            or payload.conversation_id not in (None, conversation.id)
            or payload.message != exchange.question
        ):
            raise ExchangeConflictError()
        return ExchangeData.model_validate(exchange)

    async def _history(self, conversation_id: UUID) -> list[ChatTurn]:
        exchanges, _ = await self._conversations.list_exchanges(
            conversation_id, limit=HISTORY_EXCHANGES
        )
        return [
            turn
            for exchange in reversed(exchanges)
            for turn in (
                ChatTurn(role="user", content=exchange.question),
                ChatTurn(role="assistant", content=exchange.answer[:MAX_TURN_LENGTH]),
            )
        ]

    async def _require(self, conversation_id: UUID, project_id: UUID) -> None:
        conversation = await self._conversations.get(conversation_id)
        if conversation is None or conversation.project_id != project_id:
            raise ConversationNotFoundError()

    async def _require_owned(
        self, conversation_id: UUID, owner_id: UUID
    ) -> Conversation:
        conversation = await self._conversations.get(conversation_id)
        if conversation is None:
            raise ConversationNotFoundError()
        try:
            await self._projects.require_owner(conversation.project_id, owner_id)
        except ProjectNotFoundError as exc:
            raise ConversationNotFoundError() from exc
        return conversation


def _title(question: str) -> str:
    title = " ".join(question.split())
    if len(title) <= TITLE_LENGTH:
        return title
    return title[: TITLE_LENGTH - 1].rstrip() + "…"
