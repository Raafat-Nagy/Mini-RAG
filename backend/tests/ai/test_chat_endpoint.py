from collections.abc import Iterator
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk

from app.ai.deps import get_chat_model
from app.config.settings import Settings, get_settings
from app.main import app
from app.modules.auth.deps import get_auth_service, get_current_user


@pytest.fixture
def chat_client() -> Iterator[tuple[TestClient, Mock]]:
    chat_model = Mock()
    chat_model.ainvoke = AsyncMock(
        return_value=AIMessage(
            content="Hello there.",
            usage_metadata={
                "input_tokens": 9,
                "output_tokens": 3,
                "total_tokens": 12,
            },
        )
    )

    async def fake_stream(messages):
        yield AIMessageChunk(content="Hel")
        yield AIMessageChunk(content=[{"type": "image", "text": "image metadata"}])
        yield AIMessageChunk(content=[{"type": "text", "text": "lo"}])
        yield AIMessageChunk(content=" there.")

    chat_model.astream = fake_stream
    settings = Settings(debug=True, chat_model="openai/gpt-oss-120b")

    previous_model = app.dependency_overrides.get(get_chat_model)
    previous_settings = app.dependency_overrides.get(get_settings)
    app.dependency_overrides[get_chat_model] = lambda: chat_model
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_current_user] = lambda: None

    try:
        with TestClient(app) as client:
            yield client, chat_model
    finally:
        app.dependency_overrides.pop(get_current_user, None)
        for dependency, previous in (
            (get_chat_model, previous_model),
            (get_settings, previous_settings),
        ):
            app.dependency_overrides.pop(dependency, None)
            if previous is not None:
                app.dependency_overrides[dependency] = previous


def test_chat_returns_completion(chat_client: tuple[TestClient, Mock]) -> None:
    client, chat_model = chat_client

    response = client.post(
        "/api/v1/chat",
        json={"message": "Say hi.", "system": "Answer briefly."},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["model"] == "openai/gpt-oss-120b"
    assert body["data"]["content"] == "Hello there."
    assert body["data"]["usage"]["total_tokens"] == 12
    chat_model.ainvoke.assert_awaited_once()


def test_chat_returns_only_the_text_in_mixed_content(
    chat_client: tuple[TestClient, Mock],
) -> None:
    client, chat_model = chat_client
    chat_model.ainvoke.return_value = AIMessage(
        content=[
            "أهلاً ",
            {"type": "image", "text": "image metadata"},
            {"type": "text", "text": "بك"},
        ]
    )

    response = client.post("/api/v1/chat", json={"message": "مرحبا"})

    assert response.status_code == 200
    assert response.json()["data"]["content"] == "أهلاً بك"


def test_chat_streams_chunks(chat_client: tuple[TestClient, Mock]) -> None:
    client, _ = chat_client

    response = client.post("/api/v1/chat/stream", json={"message": "Count."})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.strip().split("\n\n") == [
        'data: {"content": "Hel"}',
        'data: {"content": "lo"}',
        'data: {"content": " there."}',
        "data: [DONE]",
    ]


def test_chat_rejects_empty_message(chat_client: tuple[TestClient, Mock]) -> None:
    client, chat_model = chat_client

    response = client.post("/api/v1/chat", json={"message": ""})

    assert response.status_code == 422
    chat_model.ainvoke.assert_not_awaited()


def test_chat_is_hidden_when_debug_is_disabled() -> None:
    chat_model = Mock()
    chat_model.ainvoke = AsyncMock()
    settings = Settings(debug=False, chat_model="openai/gpt-oss-120b")

    previous_model = app.dependency_overrides.get(get_chat_model)
    previous_settings = app.dependency_overrides.get(get_settings)
    app.dependency_overrides[get_chat_model] = lambda: chat_model
    app.dependency_overrides[get_settings] = lambda: settings

    try:
        with TestClient(app) as client:
            response = client.post("/api/v1/chat", json={"message": "hello"})
    finally:
        for dependency, previous in (
            (get_chat_model, previous_model),
            (get_settings, previous_settings),
        ):
            app.dependency_overrides.pop(dependency, None)
            if previous is not None:
                app.dependency_overrides[dependency] = previous

    assert response.status_code == 404
    chat_model.ainvoke.assert_not_awaited()


def test_chat_is_hidden_before_resolving_the_model() -> None:
    previous_settings = app.dependency_overrides.get(get_settings)
    app.dependency_overrides[get_settings] = lambda: Settings(debug=False)

    try:
        with TestClient(app) as client:
            response = client.post("/api/v1/chat", json={"message": "hello"})
    finally:
        app.dependency_overrides.pop(get_settings, None)
        if previous_settings is not None:
            app.dependency_overrides[get_settings] = previous_settings

    assert response.status_code == 404


@pytest.mark.parametrize("path", ["chat", "chat/stream", "embeddings"])
def test_the_debug_endpoints_need_an_account(
    chat_client: tuple[TestClient, Mock], path: str
) -> None:
    client, chat_model = chat_client
    del app.dependency_overrides[get_current_user]
    app.dependency_overrides[get_auth_service] = lambda: Mock()

    try:
        response = client.post(
            f"/api/v1/{path}", json={"message": "hello", "texts": ["hello"]}
        )
    finally:
        del app.dependency_overrides[get_auth_service]

    assert response.status_code == 401
    chat_model.ainvoke.assert_not_awaited()
