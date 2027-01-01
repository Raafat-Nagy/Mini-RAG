from app.exceptions.common import AppError, ErrorCode


class FileStorageError(AppError):
    code = ErrorCode.PROCESSING_ERROR
    default_message = "The uploaded file could not be stored."


class DatabaseNotConfiguredError(AppError):
    code = ErrorCode.INTERNAL_ERROR
    default_message = "Database access is not configured."
