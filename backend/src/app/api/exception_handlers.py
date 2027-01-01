from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.responses import ApiError, ApiResponse
from app.exceptions.common import INTERNAL_ERROR_MESSAGE, AppError, ErrorCode
from app.observability.logs import REQUEST_ID_HEADER, current_id

# Domain errors carry no transport details. Unexpected/infrastructure errors
# default to 500; FastAPI/Starlette errors are translated in the other direction.
_APP_ERROR_STATUSES = {
    ErrorCode.VALIDATION_ERROR: 422,
    ErrorCode.FILE_TOO_LARGE: 413,
    ErrorCode.UNSUPPORTED_FILE_TYPE: 415,
    ErrorCode.INVALID_FILE: 422,
    ErrorCode.AI_NOT_CONFIGURED: 503,
    ErrorCode.AI_BUSY: 503,
    ErrorCode.AI_UNAVAILABLE: 503,
    ErrorCode.VECTOR_STORE_UNAVAILABLE: 503,
    ErrorCode.EMAIL_ALREADY_EXISTS: 409,
    ErrorCode.PROJECT_ALREADY_EXISTS: 409,
    ErrorCode.INVALID_CREDENTIALS: 401,
    ErrorCode.UNAUTHORIZED: 401,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.CONFLICT: 409,
    ErrorCode.QUEUE_UNAVAILABLE: 503,
}

_HTTP_STATUS_CODES = {
    400: ErrorCode.VALIDATION_ERROR,
    401: ErrorCode.UNAUTHORIZED,
    403: ErrorCode.FORBIDDEN,
    404: ErrorCode.NOT_FOUND,
    405: ErrorCode.METHOD_NOT_ALLOWED,
    409: ErrorCode.CONFLICT,
    413: ErrorCode.FILE_TOO_LARGE,
    415: ErrorCode.UNSUPPORTED_FILE_TYPE,
    422: ErrorCode.VALIDATION_ERROR,
    429: ErrorCode.TOO_MANY_REQUESTS,
}


def error_response(status_code: int, code: ErrorCode, message: str) -> JSONResponse:
    body = ApiResponse[None](
        success=False,
        message=message,
        data=None,
        error=ApiError(code=code.value),
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
    return error_response(_APP_ERROR_STATUSES.get(exc.code, 500), exc.code, exc.message)


async def http_error_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = _HTTP_STATUS_CODES.get(exc.status_code)
    if code is None:
        code = (
            ErrorCode.INTERNAL_ERROR if exc.status_code >= 500 else ErrorCode.HTTP_ERROR
        )

    if exc.status_code >= 500:
        message = INTERNAL_ERROR_MESSAGE
    else:
        message = str(exc.detail) if isinstance(exc.detail, str) else "Request failed."
    return error_response(exc.status_code, code, message)


async def request_validation_handler(
    _: Request, exc: RequestValidationError
) -> JSONResponse:
    details = exc.errors()
    message = "Request validation failed."
    if details:
        location = ".".join(str(part) for part in details[0].get("loc", ()))
        message = f"Request validation failed at {location}." if location else message
    return error_response(422, ErrorCode.VALIDATION_ERROR, message)


async def unexpected_error_handler(_: Request, exc: Exception) -> JSONResponse:
    # Keep internal exception details out of client responses.
    response = error_response(
        500,
        ErrorCode.INTERNAL_ERROR,
        INTERNAL_ERROR_MESSAGE,
    )
    # This answer is written outside RequestLogMiddleware.
    if request_id := current_id():
        response.headers[REQUEST_ID_HEADER] = request_id
    return response
