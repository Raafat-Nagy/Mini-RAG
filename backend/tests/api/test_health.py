import asyncio
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.api import health
from app.api.health import get_readiness_checks
from app.config.settings import Settings
from app.main import app


async def ok() -> None:
    return None


async def broken() -> None:
    raise ConnectionError("postgresql://user:secret@db-host/app refused")


async def hangs() -> None:
    await asyncio.sleep(60)


def get_ready(checks: dict, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(app.dependency_overrides, get_readiness_checks, lambda: checks)
    with TestClient(app) as client:
        return client.get("/health/ready")


def test_ready_when_every_service_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    response = get_ready({"database": ok, "redis": ok}, monkeypatch)

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["data"] == {
        "status": "ready",
        "checks": {"database": "ok", "redis": "ok"},
    }


def test_not_ready_names_the_failed_service_without_its_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(health, "CHECK_TIMEOUT_SECONDS", 0.05)

    response = get_ready({"database": broken, "redis": ok, "slow": hangs}, monkeypatch)

    assert response.status_code == 503
    assert response.json()["error"] == {"code": "not_ready"}
    assert response.json()["data"]["checks"] == {
        "database": "failed",
        "redis": "ok",
        "slow": "failed",
    }
    assert "secret" not in response.text


def test_the_default_checks_cover_the_services_the_api_needs() -> None:
    with TestClient(app) as client:
        checks = client.get("/health/ready").json()["data"]["checks"]

    assert set(checks) == {"database", "redis", "embeddings"}
    # No database or embeddings model is configured in the tests.
    assert checks["database"] == checks["embeddings"] == "failed"


@pytest.mark.parametrize(
    ("backend", "checked"), [("qdrant", True), ("pgvector", False)]
)
def test_qdrant_is_checked_only_when_it_holds_the_vectors(
    backend: str, checked: bool
) -> None:
    settings = Settings(vector_store_backend=backend)

    assert ("qdrant" in get_readiness_checks(settings, Mock())) is checked
