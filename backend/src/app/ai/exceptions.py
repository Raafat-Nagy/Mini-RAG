import logging
from collections.abc import Iterator
from contextlib import contextmanager

import groq
import openai

from app.exceptions.common import AppError, ErrorCode

logger = logging.getLogger(__name__)


class AIModelNotConfiguredError(AppError):
    code = ErrorCode.AI_NOT_CONFIGURED
    default_message = "The requested AI model is not configured."


class AIModelDimensionMismatchError(AppError):
    code = ErrorCode.AI_MODEL_DIMENSION_MISMATCH
    default_message = (
        "The configured embeddings dimension does not match the model output."
    )


class ChatModelBusyError(AppError):
    code = ErrorCode.AI_BUSY
    default_message = (
        "The chat model has reached its usage limit. Wait a little, then ask again."
    )


class ChatModelUnavailableError(AppError):
    code = ErrorCode.AI_UNAVAILABLE
    default_message = "The chat model is not responding. Try again in a moment."


@contextmanager
def reports_chat_model() -> Iterator[None]:
    """Turn the provider's failures that may pass by themselves into clear errors."""
    try:
        yield
    except (groq.APIError, openai.APIError) as error:
        # A broken connection, or one that stops midway, has no status.
        status = getattr(error, "status_code", None)
        if status is not None and status != 429 and status < 500:
            raise
        logger.warning("The chat model failed: %s", error)
        if status == 429:
            raise ChatModelBusyError() from error
        raise ChatModelUnavailableError() from error
