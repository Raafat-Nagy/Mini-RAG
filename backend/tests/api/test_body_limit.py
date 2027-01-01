import asyncio
import json
from typing import Any

import pytest

from app.config.settings import get_settings
from app.main import app

MB = 1024 * 1024
LIMIT = get_settings().max_upload_size + MB


@pytest.mark.parametrize(
    ("path", "content_type"),
    [
        ("/api/v1/auth/login", b"application/json"),
        (
            "/api/v1/documents/upload",
            b"multipart/form-data; boundary=b",
        ),
    ],
)
@pytest.mark.parametrize("declared", [True, False])
def test_a_large_body_is_refused_before_it_is_read(
    path: str, content_type: bytes, declared: bool
) -> None:
    total = LIMIT * 4
    headers = [(b"content-type", content_type)]
    if declared:
        headers.append((b"content-length", str(total).encode()))
    read = 0
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal read
        # The form starts with a part header, and then the file follows.
        start = (
            b'--b\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n'
        )
        body = (start if read == 0 else b"").ljust(MB, b"x")
        read += MB
        return {"type": "http.request", "body": body, "more_body": read < total}

    async def send(message: Any) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "query_string": b"",
        "headers": headers,
    }
    asyncio.run(app(scope, receive, send))

    assert read <= (0 if declared else LIMIT + MB)
    assert sent[0]["status"] == 413
    assert b"x-request-id" in dict(sent[0]["headers"])
    assert json.loads(sent[1]["body"])["error"]["code"] == "file_too_large"
