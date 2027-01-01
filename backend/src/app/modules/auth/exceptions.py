from app.exceptions.common import AppError, ErrorCode


class EmailAlreadyExistsError(AppError):
    code = ErrorCode.EMAIL_ALREADY_EXISTS
    default_message = "An account with this email already exists."


class InvalidCredentialsError(AppError):
    code = ErrorCode.INVALID_CREDENTIALS
    default_message = "Email or password is incorrect."


class UnauthorizedError(AppError):
    code = ErrorCode.UNAUTHORIZED
    default_message = "A valid access token is required."


class AuthenticationNotConfiguredError(AppError):
    code = ErrorCode.INTERNAL_ERROR
    default_message = "Authentication is not configured."
