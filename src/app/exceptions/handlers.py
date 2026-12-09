from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.exceptions.common import INTERNAL_ERROR_MESSAGE, AppError, ErrorCode
from app.schemas.responses import ApiError, ApiResponse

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
    return error_response(exc.status_code, exc.code, exc.message)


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
    return error_response(
        500,
        ErrorCode.INTERNAL_ERROR,
        INTERNAL_ERROR_MESSAGE,
    )
