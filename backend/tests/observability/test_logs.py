import logging
from logging.config import dictConfig

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from app.api.exception_handlers import unexpected_error_handler
from app.observability.logs import (
    LOG_CONFIG,
    REQUEST_ID_HEADER,
    CurrentIdFilter,
    RequestLogMiddleware,
    current_id,
    log_as,
)


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.add_middleware(RequestLogMiddleware)
    app.add_exception_handler(Exception, unexpected_error_handler)

    @app.get("/id")
    async def read_id() -> str | None:
        return current_id()

    @app.get("/stream")
    async def stream() -> StreamingResponse:
        async def parts():
            for _ in range(2):
                yield f"{current_id()}\n"

        return StreamingResponse(parts())

    @app.get("/broken")
    async def broken() -> None:
        raise RuntimeError("secret detail")

    @app.get("/health")
    async def health() -> None:
        return None

    return TestClient(app, raise_server_exceptions=False)


def lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage() for r in caplog.records if r.name == "app.observability.logs"
    ]


def test_each_request_has_its_own_id(client: TestClient) -> None:
    first, second = client.get("/id"), client.get("/id")

    assert first.headers[REQUEST_ID_HEADER] == first.json()
    assert first.json() != second.json()


def test_a_streamed_answer_keeps_the_id_until_its_end(client: TestClient) -> None:
    response = client.get("/stream")

    request_id = response.headers[REQUEST_ID_HEADER]
    assert response.text.split() == [request_id, request_id]


def test_an_unexpected_error_still_has_an_id_and_a_line(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    response = client.get("/broken")

    assert response.status_code == 500
    assert response.headers[REQUEST_ID_HEADER]
    [line] = lines(caplog)
    assert line.startswith("GET /broken 500 in ")


def test_the_line_of_a_request_leaves_out_the_query_and_stays_one_line(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    client.get("/no%0Asuch%0Apath?q=private")

    [line] = lines(caplog)
    assert line.startswith("GET /no%0Asuch%0Apath 404 in ")
    assert "private" not in line


def test_a_healthy_check_is_not_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    client.get("/health")

    assert lines(caplog) == []


def test_every_line_carries_the_current_id() -> None:
    def id_of_a_line() -> str:
        record = logging.makeLogRecord({"msg": "text"})
        CurrentIdFilter().filter(record)
        return record.current_id  # type: ignore[attr-defined]

    with log_as("job-1"):
        assert id_of_a_line() == "job-1"
    assert id_of_a_line() == "-"


def test_the_worker_uses_the_same_format(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.queue import celery_app

    used = []
    monkeypatch.setattr(celery_app, "dictConfig", used.append)

    celery_app.setup_logging.send(sender=None)

    assert used == [LOG_CONFIG]


def test_the_format_is_valid() -> None:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    try:
        dictConfig(LOG_CONFIG)
        [handler] = root.handlers
        record = logging.makeLogRecord(
            {"msg": "text", "name": "app", "levelname": "INFO"}
        )
        handler.filter(record)
        assert handler.format(record).endswith("INFO [-] app: text")
    finally:
        root.handlers, root.level = handlers, level
        for name in LOG_CONFIG["loggers"]:
            logging.getLogger(name).setLevel(logging.NOTSET)
