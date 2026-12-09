import json
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.ai.messages import message_text, message_usage
from app.api.deps import ChatModelDep, RequireDebugDep, SettingsDep
from app.schemas.chat import ChatData, ChatRequest
from app.schemas.responses import ApiResponse

router = APIRouter()

DESCRIPTION = (
    "Debug-only chat endpoints. They are available only when DEBUG is enabled."
)


def _messages(payload: ChatRequest) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    if payload.system:
        messages.append(SystemMessage(content=payload.system))
    messages.append(HumanMessage(content=payload.message))
    return messages


@router.post(
    "",
    response_model=ApiResponse[ChatData],
    summary="Chat with the configured model",
    description=DESCRIPTION,
)
async def chat(
    payload: ChatRequest,
    _: RequireDebugDep,
    chat_model: ChatModelDep,
    settings: SettingsDep,
) -> ApiResponse[ChatData]:
    result: AIMessage = await chat_model.ainvoke(_messages(payload))
    data = ChatData(
        model=settings.chat_model or "",
        content=message_text(result.content),
        usage=message_usage(result),
    )
    return ApiResponse(
        success=True,
        message="Chat completion generated.",
        data=data,
    )


@router.post(
    "/stream",
    summary="Stream a chat completion as server-sent events",
    description=DESCRIPTION,
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def stream_chat(
    payload: ChatRequest,
    _: RequireDebugDep,
    chat_model: ChatModelDep,
    settings: SettingsDep,
) -> StreamingResponse:
    messages = _messages(payload)

    async def events() -> AsyncIterator[str]:
        try:
            async for chunk in chat_model.astream(messages):
                text = message_text(chunk.content)
                if text:
                    yield f"data: {json.dumps({'content': text}, ensure_ascii=False)}\n\n"
        except Exception as error:  # noqa: BLE001
            yield f"data: {json.dumps({'error': str(error)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
