from app.exceptions.common import AppError, ErrorCode


class JobNotFoundError(AppError):
    code = ErrorCode.NOT_FOUND
    default_message = "Job not found."


class JobConflictError(AppError):
    code = ErrorCode.CONFLICT
    default_message = "The project already has a different unfinished job."


class QueueUnavailableError(AppError):
    code = ErrorCode.QUEUE_UNAVAILABLE
    default_message = "The task queue is unavailable. Try again later."
