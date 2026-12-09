from app.exceptions.ai import (
    AIModelDimensionMismatchError,
    AIModelNotConfiguredError,
)
from app.exceptions.auth import (
    AuthenticationNotConfiguredError,
    EmailAlreadyExistsError,
    InvalidCredentialsError,
    UnauthorizedError,
)
from app.exceptions.common import INTERNAL_ERROR_MESSAGE, AppError, ErrorCode
from app.exceptions.documents import (
    DocumentNotFoundError,
    FileTooLargeError,
    InvalidFileError,
    InvalidProcessingConfigurationError,
    InvalidStoredFilenameError,
    UnsupportedFileTypeError,
)
from app.exceptions.infrastructure import (
    DatabaseNotConfiguredError,
    FileStorageError,
    QdrantNotConfiguredError,
)
from app.exceptions.projects import ProjectAlreadyExistsError, ProjectNotFoundError

__all__ = [
    "INTERNAL_ERROR_MESSAGE",
    "AIModelDimensionMismatchError",
    "AIModelNotConfiguredError",
    "AppError",
    "AuthenticationNotConfiguredError",
    "DatabaseNotConfiguredError",
    "DocumentNotFoundError",
    "EmailAlreadyExistsError",
    "ErrorCode",
    "FileStorageError",
    "FileTooLargeError",
    "InvalidCredentialsError",
    "InvalidFileError",
    "InvalidProcessingConfigurationError",
    "InvalidStoredFilenameError",
    "ProjectAlreadyExistsError",
    "ProjectNotFoundError",
    "QdrantNotConfiguredError",
    "UnauthorizedError",
    "UnsupportedFileTypeError",
]
