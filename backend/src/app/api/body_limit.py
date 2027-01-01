"""Refuse a large request before its body is read."""

from fastapi import HTTPException
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.exception_handlers import error_response
from app.exceptions.common import ErrorCode

MESSAGE = "The request is larger than the upload limit."


class BodyLimitMiddleware:
    """FastAPI reads a form before it checks the token, so the limit is set here.

    FastAPI's own max_body_size answers in plain text and skips the request log.
    """

    def __init__(self, app: ASGIApp, max_size: int) -> None:
        self._app = app
        self._max_size = max_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdecimal() and int(declared) > self._max_size:
            response = error_response(413, ErrorCode.FILE_TOO_LARGE, MESSAGE)
            await response(scope, receive, send)
            return

        # A chunked request declares no size.
        received = 0

        async def receive_within_limit() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self._max_size:
                raise HTTPException(413, MESSAGE)
            return message

        await self._app(scope, receive_within_limit, send)
