from app.exceptions.common import AppError, ErrorCode


class FileTooLargeError(AppError):
    code = ErrorCode.FILE_TOO_LARGE
    status_code = 413

    def __init__(self, max_size_bytes: int) -> None:
        super().__init__(
            f"File exceeds the maximum allowed size of {max_size_bytes} bytes."
        )


class UnsupportedFileTypeError(AppError):
    code = ErrorCode.UNSUPPORTED_FILE_TYPE
    status_code = 415

    def __init__(self, allowed_extensions: list[str] | tuple[str, ...]) -> None:
        allowed = ", ".join(allowed_extensions)
        super().__init__(f"Unsupported file type. Allowed extensions are {allowed}.")


class InvalidFileError(AppError):
    code = ErrorCode.INVALID_FILE
    status_code = 422
    default_message = "The uploaded file is invalid or contains no readable text."


class InvalidStoredFilenameError(AppError):
    code = ErrorCode.VALIDATION_ERROR
    status_code = 422
    default_message = "Invalid stored filename."


class InvalidProcessingConfigurationError(AppError):
    code = ErrorCode.VALIDATION_ERROR
    status_code = 422
    default_message = "chunk_overlap must be smaller than chunk_size."


class DocumentNotFoundError(AppError):
    code = ErrorCode.NOT_FOUND
    status_code = 404
    default_message = "Document not found."
