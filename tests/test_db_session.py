import asyncio
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.db import session as db_session


class FakeTransaction:
    def __init__(self, state: dict[str, int]) -> None:
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, exception_type, *_):
        key = "commits" if exception_type is None else "rollbacks"
        self.state[key] += 1
        return False


class FakeSession:
    def __init__(self, state: dict[str, int]) -> None:
        self.state = state
        self.info: dict[str, list] = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        self.state["closes"] += 1
        return False

    def begin(self):
        return FakeTransaction(self.state)


class FakeSessionFactory:
    def __init__(self, state: dict[str, int]) -> None:
        self.session = FakeSession(state)

    def __call__(self):
        return self.session


def test_db_session_commits_after_successful_request(monkeypatch) -> None:
    state = {"commits": 0, "rollbacks": 0, "closes": 0}
    factory = FakeSessionFactory(state)
    monkeypatch.setattr(db_session, "get_session_factory", lambda _: factory)

    async def run_dependency() -> None:
        dependency = db_session.get_db_session(
            Settings(database_url="postgresql+asyncpg://user:pass@localhost/db")
        )
        assert await anext(dependency) is factory.session
        callbacks = []
        db_session.register_transaction_callbacks(
            factory.session, after_commit=lambda: callbacks.append("committed")
        )
        with pytest.raises(StopAsyncIteration):
            await anext(dependency)
        assert callbacks == ["committed"]

    asyncio.run(run_dependency())
    assert state == {"commits": 1, "rollbacks": 0, "closes": 1}


def test_db_session_rolls_back_when_request_fails(monkeypatch) -> None:
    state = {"commits": 0, "rollbacks": 0, "closes": 0}
    factory = FakeSessionFactory(state)
    monkeypatch.setattr(db_session, "get_session_factory", lambda _: factory)

    async def run_dependency() -> None:
        dependency = db_session.get_db_session(
            Settings(database_url="postgresql+asyncpg://user:pass@localhost/db")
        )
        assert await anext(dependency) is factory.session
        callbacks = []
        db_session.register_transaction_callbacks(
            factory.session, after_rollback=lambda: callbacks.append("rolled back")
        )
        with pytest.raises(RuntimeError, match="request failed"):
            await dependency.athrow(RuntimeError("request failed"))
        assert callbacks == ["rolled back"]

    asyncio.run(run_dependency())
    assert state == {"commits": 0, "rollbacks": 1, "closes": 1}


def test_fastapi_reuses_one_database_session_for_request_dependencies() -> None:
    state = {"calls": 0}
    shared_session = object()
    test_app = FastAPI()
    session_dependency = Annotated[
        object,
        Depends(db_session.get_db_session, scope="function"),
    ]

    async def override_session():
        state["calls"] += 1
        yield shared_session

    async def first_repository(session: session_dependency) -> object:
        return session

    async def second_repository(session: session_dependency) -> object:
        return session

    @test_app.get("/session-check")
    async def session_check(
        first: Annotated[object, Depends(first_repository)],
        second: Annotated[object, Depends(second_repository)],
    ) -> dict[str, bool]:
        return {"same_session": first is second}

    test_app.dependency_overrides[db_session.get_db_session] = override_session
    with TestClient(test_app) as client:
        response = client.get("/session-check")

    assert response.status_code == 200
    assert response.json() == {"same_session": True}
    assert state["calls"] == 1
