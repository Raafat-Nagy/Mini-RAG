import asyncio
import json

from fastapi import Request
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.ai.exceptions import AIModelDimensionMismatchError, AIModelNotConfiguredError
from app.api.exception_handlers import (
    _HTTP_STATUS_CODES,
    app_error_handler,
    error_response,
    http_error_handler,
    unexpected_error_handler,
)
from app.exceptions import AppError, ErrorCode, FileStorageError
from app.modules.auth.exceptions import (
    EmailAlreadyExistsError,
    InvalidCredentialsError,
    UnauthorizedError,
)
from app.modules.documents.exceptions import (
    DocumentNotFoundError,
    FileTooLargeError,
    InvalidFileError,
    UnsupportedFileTypeError,
)
from app.modules.projects.exceptions import ProjectAlreadyExistsError


def test_app_error_handler_maps_domain_codes_to_http_responses() -> None:
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": []})
    cases = [
        (AIModelNotConfiguredError(), ErrorCode.AI_NOT_CONFIGURED, 503),
        (AIModelDimensionMismatchError(), ErrorCode.AI_MODEL_DIMENSION_MISMATCH, 500),
        (FileStorageError(), ErrorCode.PROCESSING_ERROR, 500),
        (EmailAlreadyExistsError(), ErrorCode.EMAIL_ALREADY_EXISTS, 409),
        (ProjectAlreadyExistsError(), ErrorCode.PROJECT_ALREADY_EXISTS, 409),
        (InvalidCredentialsError(), ErrorCode.INVALID_CREDENTIALS, 401),
        (UnauthorizedError(), ErrorCode.UNAUTHORIZED, 401),
        (DocumentNotFoundError(), ErrorCode.NOT_FOUND, 404),
        (InvalidFileError(), ErrorCode.INVALID_FILE, 422),
        (FileTooLargeError(100), ErrorCode.FILE_TOO_LARGE, 413),
        (
            UnsupportedFileTypeError((".pdf", ".txt")),
            ErrorCode.UNSUPPORTED_FILE_TYPE,
            415,
        ),
    ]

    for error, code, status_code in cases:
        assert isinstance(error, AppError)
        assert error.code == code
        response = asyncio.run(app_error_handler(request, error))
        assert response.status_code == status_code
        assert json.loads(response.body)["error"] == {"code": code.value}
        assert str(error) == error.message


def test_http_status_mapping_uses_specific_error_codes() -> None:
    assert _HTTP_STATUS_CODES == {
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


def test_http_5xx_hides_internal_exception_details() -> None:
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": []})
    response = asyncio.run(
        http_error_handler(
            request,
            StarletteHTTPException(503, detail="database password: secret"),
        )
    )
    body = json.loads(response.body)

    assert response.status_code == 503
    assert body["message"] == "An unexpected internal error occurred."
    assert body["error"] == {"code": "internal_error"}
    assert "secret" not in response.body.decode()

    response = asyncio.run(
        unexpected_error_handler(request, RuntimeError("implementation secret"))
    )
    assert response.status_code == 500
    assert "implementation secret" not in response.body.decode()


def test_error_response_keeps_the_standard_envelope() -> None:
    response = error_response(401, ErrorCode.UNAUTHORIZED, "Authentication required.")

    assert response.status_code == 401
    assert response.body == (
        b'{"success":false,"message":"Authentication required.",'
        b'"data":null,"error":{"code":"unauthorized"}}'
    )
