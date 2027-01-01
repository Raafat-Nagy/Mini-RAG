import logging
from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse

from app.api.responses import ApiResponse
from app.exceptions.common import INTERNAL_ERROR_MESSAGE, AppError, ErrorCode
from app.modules.auth.deps import CurrentUserDep
from app.modules.conversations.chat import ask
from app.modules.conversations.deps import (
    ConversationScopeDep,
    ConversationServiceDep,
)
from app.modules.conversations.schemas import (
    ChatEvent,
    ChatRequest,
    ConversationData,
    ConversationUpdate,
    DoneEvent,
    ErrorEvent,
    ExchangeData,
    TextEvent,
)
from app.modules.rag.deps import RagServiceDep
from app.pagination import (
    DEFAULT_PAGE_LIMIT,
    MAX_PAGE_LIMIT,
    MIN_PAGE_LIMIT,
    PaginatedData,
)

logger = logging.getLogger(__name__)

project_router = APIRouter()
router = APIRouter()

LimitQuery = Annotated[int, Query(ge=MIN_PAGE_LIMIT, le=MAX_PAGE_LIMIT)]
OffsetQuery = Annotated[int, Query(ge=0)]


class EventStream(StreamingResponse):
    media_type = "text/event-stream"


@project_router.post(
    "/{project_id}/chat",
    response_model=ApiResponse[ExchangeData],
    summary="Answer a question from a project's documents",
    description=(
        "Plans one or two searches from the message and the last exchanges of the "
        "conversation, keeps the best chunks of this project, searches once more if "
        "they are not enough, and answers from them only. Saves the answer with the "
        "excerpts it used. Omit `conversation_id` to start a new conversation, and "
        "send the returned one to continue it. Retrieval follows `mode` (or "
        "SEARCH_MODE), and the excerpts are always filtered by their cosine "
        "similarity. When nothing relevant is found, the answer says so."
    ),
)
async def project_chat(
    project_id: UUID,
    payload: ChatRequest,
    user: CurrentUserDep,
    scope: ConversationScopeDep,
    rag: RagServiceDep,
) -> ApiResponse[ExchangeData]:
    exchange = None
    async for part in ask(project_id, user.id, payload, scope=scope, answer=rag.answer):
        if isinstance(part, ExchangeData):
            exchange = part
    return ApiResponse(success=True, message="Answer generated.", data=exchange)


@project_router.post(
    "/{project_id}/chat/stream",
    response_class=EventStream,
    responses={200: {"model": ChatEvent}},
    summary="Answer a question, sending the answer as it is written",
    description=(
        "Takes the same body as `/chat` and answers with server-sent events. Each "
        "`data:` line is one JSON event: `text` carries the next piece of the "
        "answer, then `done` carries the saved exchange. A failure before the first "
        "piece is a normal error response; a later one is an `error` event, and "
        "nothing is saved."
    ),
)
async def stream_project_chat(
    project_id: UUID,
    payload: ChatRequest,
    user: CurrentUserDep,
    scope: ConversationScopeDep,
    rag: RagServiceDep,
) -> EventStream:
    parts = ask(project_id, user.id, payload, scope=scope, answer=rag.answer)
    # Wait for the first part here, while an error can still set the status code.
    first = await anext(parts)

    async def events() -> AsyncIterator[str]:
        try:
            yield _event(first)
            async for part in parts:
                yield _event(part)
        except AppError as exc:
            yield _sse(ErrorEvent(code=exc.code, message=exc.message))
        except Exception:
            logger.exception("The answer stopped before its end")
            yield _sse(
                ErrorEvent(
                    code=ErrorCode.INTERNAL_ERROR, message=INTERNAL_ERROR_MESSAGE
                )
            )

    # Proxies such as nginx would otherwise hold the text back.
    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return EventStream(events(), headers=headers)


def _event(part: str | ExchangeData) -> str:
    if isinstance(part, str):
        return _sse(TextEvent(text=part))
    return _sse(DoneEvent(exchange=part))


def _sse(event: TextEvent | DoneEvent | ErrorEvent) -> str:
    return f"data: {event.model_dump_json()}\n\n"


@project_router.get(
    "/{project_id}/conversations",
    response_model=ApiResponse[PaginatedData[ConversationData]],
    summary="List the conversations of a project",
    description="The conversation with the latest answer comes first.",
)
async def list_conversations(
    project_id: UUID,
    user: CurrentUserDep,
    conversations: ConversationServiceDep,
    limit: LimitQuery = DEFAULT_PAGE_LIMIT,
    offset: OffsetQuery = 0,
) -> ApiResponse[PaginatedData[ConversationData]]:
    page = await conversations.list_for_project(
        project_id, user.id, limit=limit, offset=offset
    )
    return ApiResponse(
        success=True, message="Conversations retrieved successfully.", data=page
    )


@router.get(
    "/{conversation_id}/exchanges",
    response_model=ApiResponse[PaginatedData[ExchangeData]],
    summary="Read the questions and answers of a conversation",
    description="The newest exchange comes first; raise `offset` to read older ones.",
)
async def list_exchanges(
    conversation_id: UUID,
    user: CurrentUserDep,
    conversations: ConversationServiceDep,
    limit: LimitQuery = DEFAULT_PAGE_LIMIT,
    offset: OffsetQuery = 0,
) -> ApiResponse[PaginatedData[ExchangeData]]:
    page = await conversations.list_exchanges(
        conversation_id, user.id, limit=limit, offset=offset
    )
    return ApiResponse(
        success=True, message="Exchanges retrieved successfully.", data=page
    )


@router.patch(
    "/{conversation_id}",
    response_model=ApiResponse[ConversationData],
    summary="Rename a conversation",
)
async def rename_conversation(
    conversation_id: UUID,
    payload: ConversationUpdate,
    user: CurrentUserDep,
    conversations: ConversationServiceDep,
) -> ApiResponse[ConversationData]:
    conversation = await conversations.rename(conversation_id, user.id, payload.title)
    return ApiResponse(
        success=True, message="Conversation renamed successfully.", data=conversation
    )


@router.delete(
    "/{conversation_id}",
    response_model=ApiResponse[None],
    summary="Delete a conversation",
    description=(
        "Permanently deletes the conversation with its questions and answers. The "
        "project's documents stay."
    ),
)
async def delete_conversation(
    conversation_id: UUID, user: CurrentUserDep, conversations: ConversationServiceDep
) -> ApiResponse[None]:
    await conversations.delete(conversation_id, user.id)
    return ApiResponse(success=True, message="Conversation deleted successfully.")
