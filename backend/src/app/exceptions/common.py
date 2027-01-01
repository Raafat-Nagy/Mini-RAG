from enum import StrEnum
from typing import ClassVar

INTERNAL_ERROR_MESSAGE = "An unexpected internal error occurred."


class ErrorCode(StrEnum):
    VALIDATION_ERROR = "validation_error"
    FILE_TOO_LARGE = "file_too_large"
    UNSUPPORTED_FILE_TYPE = "unsupported_file_type"
    INVALID_FILE = "invalid_file"
    PROCESSING_ERROR = "processing_error"
    AI_NOT_CONFIGURED = "ai_not_configured"
    AI_BUSY = "ai_busy"
    AI_UNAVAILABLE = "ai_unavailable"
    AI_MODEL_DIMENSION_MISMATCH = "ai_model_dimension_mismatch"
    EMAIL_ALREADY_EXISTS = "email_already_exists"
    PROJECT_ALREADY_EXISTS = "project_already_exists"
    INVALID_CREDENTIALS = "invalid_credentials"
    UNAUTHORIZED = "unauthorized"
    FORBIDDEN = "forbidden"
    NOT_FOUND = "not_found"
    METHOD_NOT_ALLOWED = "method_not_allowed"
    CONFLICT = "conflict"
    TOO_MANY_REQUESTS = "too_many_requests"
    VECTOR_STORE_UNAVAILABLE = "vector_store_unavailable"
    QUEUE_UNAVAILABLE = "queue_unavailable"
    NOT_READY = "not_ready"
    HTTP_ERROR = "http_error"
    INTERNAL_ERROR = "internal_error"


class AppError(Exception):
    """Expected application failure with a stable code and a safe message."""

    code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_message: ClassVar[str] = INTERNAL_ERROR_MESSAGE

    def __init__(self, message: str | None = None) -> None:
        self.message = message or self.default_message
        super().__init__(self.message)


class TemporaryError(AppError):
    """A failure that may pass by itself, so background jobs try again."""
