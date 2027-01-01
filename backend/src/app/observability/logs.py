"""One log format for the API and the worker, with the request or job of each line."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import Any
from urllib.parse import quote
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
# The id of the request or the job that is running now.
_current_id: ContextVar[str | None] = ContextVar("current_id", default=None)


class CurrentIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.current_id = _current_id.get() or "-"
        return True


LOG_CONFIG: dict[str, Any] = {
    "version": 1,
    "disable_existing_loggers": False,
    "filters": {"current_id": {"()": CurrentIdFilter}},
    "formatters": {
        "default": {
            "format": "%(asctime)s %(levelname)s [%(current_id)s] %(name)s: %(message)s"
        }
    },
    "handlers": {
        "default": {
            "class": "logging.StreamHandler",
            "filters": ["current_id"],
            "formatter": "default",
        }
    },
    "root": {"level": "INFO", "handlers": ["default"]},
    # A line for every call to a model or to Qdrant would hide the others.
    "loggers": {"httpx": {"level": "WARNING"}, "httpx2": {"level": "WARNING"}},
}


def current_id() -> str | None:
    return _current_id.get()


@contextmanager
def log_as(value: str) -> Iterator[None]:
    token = _current_id.set(value)
    try:
        yield
    finally:
        _current_id.reset(token)


class RequestLogMiddleware:
    """Give each request an id, and log how it ended.

    Plain ASGI, so a streamed answer passes through as it is written and its time
    includes the whole stream.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        request_id = uuid4().hex
        # Not reset: an unexpected error is answered and logged outside this class.
        _current_id.set(request_id)
        status = 500
        started = perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self._app(scope, receive, send_with_id)
        finally:
            # Health checks repeat every few seconds, so only a failed one matters.
            if status >= 400 or not scope["path"].startswith("/health"):
                logger.info(
                    "%s %s %s in %.0f ms",
                    scope["method"],
                    # Quoted, so a path cannot add a line of its own to the log.
                    quote(scope["path"]),
                    status,
                    (perf_counter() - started) * 1000,
                )
