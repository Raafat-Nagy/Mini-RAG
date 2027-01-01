"""Map LangChain usage metadata to the API's token counts."""

from langchain_core.messages import AIMessage

from app.ai.schemas import ChatUsage


def message_usage(message: AIMessage) -> ChatUsage | None:
    usage = message.usage_metadata
    if not usage:
        return None
    return ChatUsage(
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens"),
    )
