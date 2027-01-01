"""Answer a question inside its conversation, as a stream."""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from uuid import UUID

from app.modules.conversations.schemas import ChatRequest, ExchangeData
from app.modules.conversations.service import ConversationService
from app.modules.rag.public import RagData, RagRequest

# Each use is one transaction. The dependency's own session cannot be used here: it
# ends before a streamed response does.
ConversationScope = Callable[[], AbstractAsyncContextManager[ConversationService]]
# Must return the database connection to the pool before it calls a model.
AnswerQuestion = Callable[[UUID, UUID, RagRequest], AsyncIterator[str | RagData]]


async def ask(
    project_id: UUID,
    owner_id: UUID,
    payload: ChatRequest,
    *,
    scope: ConversationScope,
    answer: AnswerQuestion,
) -> AsyncIterator[str | ExchangeData]:
    """Yield the answer as it is written, then the saved exchange."""
    async with scope() as conversations:
        request = await conversations.prepare(project_id, owner_id, payload)
    if isinstance(request, ExchangeData):
        yield request
        return

    async for part in answer(project_id, owner_id, request):
        if isinstance(part, str):
            yield part
            continue
        async with scope() as conversations:
            exchange = await conversations.save(project_id, owner_id, payload, part)
        # After the commit, so a client that reads it back finds it.
        yield exchange
