from app.exceptions.common import AppError, ErrorCode


class AIModelNotConfiguredError(AppError):
    code = ErrorCode.AI_NOT_CONFIGURED
    status_code = 503
    default_message = "The requested AI model is not configured."


class AIModelDimensionMismatchError(AppError):
    code = ErrorCode.AI_MODEL_DIMENSION_MISMATCH
    status_code = 500
    default_message = (
        "The configured embeddings dimension does not match the model output."
    )
