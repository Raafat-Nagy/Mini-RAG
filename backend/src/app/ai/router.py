import json
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.ai.deps import ChatModelDep, EmbeddingsDep
from app.ai.messages import message_usage
from app.ai.schemas import ChatData, ChatRequest, EmbeddingData, EmbeddingRequest
from app.api.deps import RequireDebugDep, SettingsDep
from app.api.responses import ApiResponse
from app.modules.auth.deps import CurrentUserDep

router = APIRouter()

DESCRIPTION = (
    "Debug-only chat endpoints. They need an account, and are available only when "
    "DEBUG is enabled."
)


def _messages(payload: ChatRequest) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    if payload.system:
        messages.append(SystemMessage(content=payload.system))
    messages.append(HumanMessage(content=payload.message))
    return messages


@router.post(
    "/embeddings",
    tags=["Embeddings"],
    response_model=ApiResponse[EmbeddingData],
    summary="Embed texts",
    description=(
        "Debug-only endpoint that returns the embeddings of the given texts. "
        "It needs an account, and is available only when DEBUG is enabled."
    ),
)
def embed_texts(
    payload: EmbeddingRequest,
    _: RequireDebugDep,
    _user: CurrentUserDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> ApiResponse[EmbeddingData]:
    vectors = embeddings.embed_documents(payload.texts)
    data = EmbeddingData(
        model=settings.embeddings_model or "",
        dimension=len(vectors[0]),
        count=len(vectors),
        vectors=vectors,
    )
    return ApiResponse(
        success=True,
        message=f"{len(vectors)} embeddings generated.",
        data=data,
    )


@router.post(
    "/chat",
    tags=["Chat"],
    response_model=ApiResponse[ChatData],
    summary="Chat with the configured model",
    description=DESCRIPTION,
)
async def chat(
    payload: ChatRequest,
    _: RequireDebugDep,
    _user: CurrentUserDep,
    chat_model: ChatModelDep,
    settings: SettingsDep,
) -> ApiResponse[ChatData]:
    result: AIMessage = await chat_model.ainvoke(_messages(payload))
    data = ChatData(
        model=settings.chat_model or "",
        content=result.text,
        usage=message_usage(result),
    )
    return ApiResponse(
        success=True,
        message="Chat completion generated.",
        data=data,
    )


@router.post(
    "/chat/stream",
    tags=["Chat"],
    summary="Stream a chat completion as server-sent events",
    description=DESCRIPTION,
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def stream_chat(
    payload: ChatRequest,
    _: RequireDebugDep,
    _user: CurrentUserDep,
    chat_model: ChatModelDep,
    settings: SettingsDep,
) -> StreamingResponse:
    messages = _messages(payload)

    async def events() -> AsyncIterator[str]:
        try:
            async for chunk in chat_model.astream(messages):
                text = chunk.text
                if text:
                    yield f"data: {json.dumps({'content': text}, ensure_ascii=False)}\n\n"
        except Exception as error:  # noqa: BLE001
            yield f"data: {json.dumps({'error': str(error)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
