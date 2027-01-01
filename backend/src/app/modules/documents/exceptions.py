from app.exceptions.common import AppError, ErrorCode


class DocumentError(AppError):
    """An invalid or missing document can fail without aborting a whole batch."""


class FileTooLargeError(DocumentError):
    code = ErrorCode.FILE_TOO_LARGE

    def __init__(self, max_size_bytes: int) -> None:
        super().__init__(
            f"File exceeds the maximum allowed size of {max_size_bytes} bytes."
        )


class UnsupportedFileTypeError(DocumentError):
    code = ErrorCode.UNSUPPORTED_FILE_TYPE

    def __init__(self, allowed_extensions: list[str] | tuple[str, ...]) -> None:
        allowed = ", ".join(allowed_extensions)
        super().__init__(f"Unsupported file type. Allowed extensions are {allowed}.")


class InvalidFileError(DocumentError):
    code = ErrorCode.INVALID_FILE
    default_message = "The uploaded file is invalid or contains no readable text."


class InvalidStoredFilenameError(DocumentError):
    code = ErrorCode.VALIDATION_ERROR
    default_message = "Invalid stored filename."


class InvalidProcessingConfigurationError(DocumentError):
    code = ErrorCode.VALIDATION_ERROR
    default_message = "chunk_overlap must be smaller than chunk_size."


class DocumentNotFoundError(DocumentError):
    code = ErrorCode.NOT_FOUND
    default_message = "Document not found."
