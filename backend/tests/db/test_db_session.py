import asyncio
from pathlib import Path
from typing import Annotated
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.api.deps import DbSessionDep, get_db_session
from app.config.settings import Settings
from app.db import session as db_session
from app.modules.documents.models import Document
from app.modules.projects.deps import get_project_service
from app.modules.projects.models import Project


class FakeSession:
    def __init__(self, state: dict[str, int]) -> None:
        self.state = state
        self.info: dict[str, list] = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        self.state["closes"] += 1
        return False

    async def commit(self) -> None:
        self.state["commits"] += 1

    async def rollback(self) -> None:
        self.state["rollbacks"] += 1


class FakeSessionFactory:
    def __init__(self, state: dict[str, int]) -> None:
        self.session = FakeSession(state)

    def __call__(self):
        return self.session


def test_engine_keeps_scanning_the_index_past_other_projects(monkeypatch) -> None:
    create = Mock()
    monkeypatch.setattr(db_session, "create_async_engine", create)

    db_session.get_engine.__wrapped__("postgresql+asyncpg:///test")

    server_settings = create.call_args.kwargs["connect_args"]["server_settings"]
    assert server_settings["hnsw.iterative_scan"] == "strict_order"


def test_db_session_commits_after_successful_request(monkeypatch) -> None:
    state = {"commits": 0, "rollbacks": 0, "closes": 0}
    factory = FakeSessionFactory(state)
    monkeypatch.setattr(db_session, "get_session_factory", lambda _: factory)

    async def run_dependency() -> None:
        dependency = get_db_session(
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
        dependency = get_db_session(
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


def test_a_failed_commit_rolls_back_and_runs_only_rollback_callbacks(
    monkeypatch,
) -> None:
    factory = FakeSessionFactory({"commits": 0, "rollbacks": 0, "closes": 0})
    factory.session.commit = AsyncMock(side_effect=RuntimeError("commit failed"))
    monkeypatch.setattr(db_session, "get_session_factory", lambda _: factory)
    callbacks: list[str] = []

    async def run() -> None:
        async with db_session.session_scope("test") as session:
            db_session.register_transaction_callbacks(
                session,
                after_commit=lambda: callbacks.append("committed"),
                after_rollback=lambda: callbacks.append("rolled back"),
            )

    with pytest.raises(RuntimeError, match="commit failed"):
        asyncio.run(run())

    assert callbacks == ["rolled back"]
    assert factory.session.state["rollbacks"] == 1


@pytest.mark.parametrize("rollback", [False, True])
def test_project_deletion_stages_files_in_the_same_transaction(
    tmp_path: Path, monkeypatch, rollback: bool
) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("keep on rollback")
    settings = Settings(upload_dir=tmp_path)
    project = Project(id=uuid4(), owner_user_id=uuid4())
    documents = Mock()
    documents.all.return_value = [Document(storage_key=source.name)]
    factory = FakeSessionFactory({"commits": 0, "rollbacks": 0, "closes": 0})
    factory.session.scalar = AsyncMock(return_value=project)
    factory.session.scalars = AsyncMock(return_value=documents)
    factory.session.delete = AsyncMock()
    factory.session.flush = AsyncMock()
    monkeypatch.setattr(db_session, "get_session_factory", lambda _: factory)

    async def delete_project() -> None:
        async with db_session.session_scope("test") as session:
            service = get_project_service(session, settings)
            await service.delete(project.id, project.owner_user_id)
            factory.session.delete.assert_awaited_once_with(project)
            assert not source.exists()
            assert len(list(tmp_path.glob(".delete-*"))) == 1
            if rollback:
                raise RuntimeError("rollback project deletion")

    if rollback:
        with pytest.raises(RuntimeError, match="rollback project deletion"):
            asyncio.run(delete_project())
        assert source.read_text() == "keep on rollback"
    else:
        asyncio.run(delete_project())
        assert not source.exists()
    assert not list(tmp_path.glob(".delete-*"))


def test_fastapi_reuses_one_database_session_for_request_dependencies() -> None:
    state = {"calls": 0}
    shared_session = object()
    test_app = FastAPI()

    async def override_session():
        state["calls"] += 1
        yield shared_session

    async def first_repository(session: DbSessionDep) -> object:
        return session

    async def second_repository(session: DbSessionDep) -> object:
        return session

    @test_app.get("/session-check")
    async def session_check(
        first: Annotated[object, Depends(first_repository)],
        second: Annotated[object, Depends(second_repository)],
    ) -> dict[str, bool]:
        return {"same_session": first is second}

    test_app.dependency_overrides[get_db_session] = override_session
    with TestClient(test_app) as client:
        response = client.get("/session-check")

    assert response.status_code == 200
    assert response.json() == {"same_session": True}
    assert state["calls"] == 1
