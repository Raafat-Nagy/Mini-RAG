from app.exceptions.common import AppError, ErrorCode


class FileStorageError(AppError):
    code = ErrorCode.PROCESSING_ERROR
    status_code = 500
    default_message = "The uploaded file could not be stored."


class DatabaseNotConfiguredError(AppError):
    code = ErrorCode.INTERNAL_ERROR
    status_code = 500
    default_message = "Database access is not configured."


class QdrantNotConfiguredError(AppError):
    code = ErrorCode.INTERNAL_ERROR
    status_code = 500
    default_message = "The qdrant vector store backend needs QDRANT_URL."
