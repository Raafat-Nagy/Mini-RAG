"""Reading LangChain message content and usage metadata."""

from langchain_core.messages import AIMessage

from app.schemas.chat import ChatUsage


def message_text(content: str | list[str | dict]) -> str:
    """Flatten a message content that may mix strings and content blocks."""
    if isinstance(content, str):
        return content
    return "".join(
        part if isinstance(part, str) else part["text"]
        for part in content
        if isinstance(part, str) or isinstance(part.get("text"), str)
    )


def message_usage(message: AIMessage) -> ChatUsage | None:
    usage = message.usage_metadata
    if not usage:
        return None
    return ChatUsage(
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens"),
    )
