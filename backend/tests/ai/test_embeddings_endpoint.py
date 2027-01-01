from collections.abc import Iterator
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.ai.deps import get_embeddings
from app.config.settings import Settings, get_settings
from app.main import app
from app.modules.auth.deps import get_current_user


def _embeddings_mock() -> Mock:
    embeddings = Mock()
    embeddings.embed_documents.return_value = [[0.1] * 384, [0.2] * 384]
    return embeddings


@pytest.fixture
def embeddings_client() -> Iterator[tuple[TestClient, Mock]]:
    embeddings = _embeddings_mock()
    settings = Settings(debug=True, embeddings_model="all-MiniLM-L6-v2")

    previous_embeddings = app.dependency_overrides.get(get_embeddings)
    previous_settings = app.dependency_overrides.get(get_settings)
    app.dependency_overrides[get_embeddings] = lambda: embeddings
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_current_user] = lambda: None

    try:
        with TestClient(app) as client:
            yield client, embeddings
    finally:
        app.dependency_overrides.pop(get_current_user, None)
        for dependency, previous in (
            (get_embeddings, previous_embeddings),
            (get_settings, previous_settings),
        ):
            app.dependency_overrides.pop(dependency, None)
            if previous is not None:
                app.dependency_overrides[dependency] = previous


def test_embed_texts_returns_vectors(
    embeddings_client: tuple[TestClient, Mock],
) -> None:
    client, embeddings = embeddings_client

    response = client.post(
        "/api/v1/embeddings",
        json={"texts": ["hello world", "goodbye world"]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["model"] == "all-MiniLM-L6-v2"
    assert body["data"]["dimension"] == 384
    assert body["data"]["count"] == 2
    assert len(body["data"]["vectors"]) == 2
    embeddings.embed_documents.assert_called_once_with(["hello world", "goodbye world"])


def test_embed_texts_rejects_empty_input(
    embeddings_client: tuple[TestClient, Mock],
) -> None:
    client, embeddings = embeddings_client

    response = client.post("/api/v1/embeddings", json={"texts": []})

    assert response.status_code == 422
    embeddings.embed_documents.assert_not_called()


def test_embed_texts_is_hidden_when_debug_is_disabled() -> None:
    embeddings = _embeddings_mock()
    settings = Settings(debug=False, embeddings_model="all-MiniLM-L6-v2")

    previous_embeddings = app.dependency_overrides.get(get_embeddings)
    previous_settings = app.dependency_overrides.get(get_settings)
    app.dependency_overrides[get_embeddings] = lambda: embeddings
    app.dependency_overrides[get_settings] = lambda: settings

    try:
        with TestClient(app) as client:
            response = client.post("/api/v1/embeddings", json={"texts": ["hello"]})
    finally:
        for dependency, previous in (
            (get_embeddings, previous_embeddings),
            (get_settings, previous_settings),
        ):
            app.dependency_overrides.pop(dependency, None)
            if previous is not None:
                app.dependency_overrides[dependency] = previous

    assert response.status_code == 404
    embeddings.embed_documents.assert_not_called()


def test_embed_texts_is_hidden_before_resolving_the_model() -> None:
    previous_settings = app.dependency_overrides.get(get_settings)
    app.dependency_overrides[get_settings] = lambda: Settings(debug=False)

    try:
        with TestClient(app) as client:
            response = client.post("/api/v1/embeddings", json={"texts": ["hello"]})
    finally:
        app.dependency_overrides.pop(get_settings, None)
        if previous_settings is not None:
            app.dependency_overrides[get_settings] = previous_settings

    assert response.status_code == 404
