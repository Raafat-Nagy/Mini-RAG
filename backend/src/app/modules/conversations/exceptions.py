from app.exceptions.common import AppError, ErrorCode


class ConversationNotFoundError(AppError):
    code = ErrorCode.NOT_FOUND
    default_message = "Conversation not found."


class ExchangeConflictError(AppError):
    code = ErrorCode.CONFLICT
    default_message = "This id already belongs to a different question."
