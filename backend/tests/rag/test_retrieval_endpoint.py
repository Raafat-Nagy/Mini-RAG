import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db_session
from app.config.settings import Settings, get_settings
from app.main import app
from app.modules.auth.deps import get_auth_service
from app.modules.auth.models import User
from app.modules.auth.repository import DuplicateEmailError, UserRepository
from app.modules.auth.service import AuthService
from app.modules.projects.deps import get_project_service
from app.modules.projects.models import Project
from app.modules.projects.public import ProjectNotFoundError
from app.modules.projects.repository import (
    DuplicateProjectNameError,
    ProjectRepository,
)
from app.modules.projects.service import ProjectService
from app.modules.rag.deps import get_embedding_service, get_retrieval_service
from app.modules.rag.schemas.search import SearchRequest
from app.modules.rag.services.indexing import EmbeddingService
from app.modules.rag.services.retrieval import RetrievalService
from app.modules.rag.vector_db.base import ChunkVector, SearchMode, VectorMatch


class InMemoryUserRepository(UserRepository):
    def __init__(self) -> None:
        self.users_by_email: dict[str, User] = {}
        self.users_by_id: dict[UUID, User] = {}

    async def get_by_email(self, email: str) -> User | None:
        return self.users_by_email.get(email)

    async def get_by_id(self, user_id: UUID) -> User | None:
        return self.users_by_id.get(user_id)

    async def create(self, user: User) -> User:
        if user.email in self.users_by_email:
            raise DuplicateEmailError
        user.id = uuid4()
        user.created_at = datetime.now(UTC)
        self.users_by_email[user.email] = user
        self.users_by_id[user.id] = user
        return user


class InMemoryProjectRepository(ProjectRepository):
    def __init__(self) -> None:
        self.projects: list[Project] = []

    async def get_for_owner(self, project_id: UUID, owner_id: UUID) -> Project | None:
        return next(
            (
                project
                for project in self.projects
                if project.id == project_id and project.owner_user_id == owner_id
            ),
            None,
        )

    async def require_owner(self, project_id: UUID, owner_id: UUID) -> None:
        if await self.get_for_owner(project_id, owner_id) is None:
            raise ProjectNotFoundError()

    async def get_by_owner_and_name(self, owner_id: UUID, name: str) -> Project | None:
        return next(
            (
                project
                for project in self.projects
                if project.owner_user_id == owner_id and project.name == name
            ),
            None,
        )

    async def list_for_owner(
        self, owner_id: UUID, limit: int, offset: int
    ) -> tuple[list[Project], int]:
        projects = [
            project for project in self.projects if project.owner_user_id == owner_id
        ]
        return projects[offset : offset + limit], len(projects)

    async def update(self, project: Project) -> Project:
        project.updated_at = datetime.now(UTC)
        return project

    async def create(self, project: Project) -> Project:
        if await self.get_by_owner_and_name(project.owner_user_id, project.name):
            raise DuplicateProjectNameError
        now = datetime.now(UTC)
        project.id = uuid4()
        project.created_at = now
        project.updated_at = now
        self.projects.append(project)
        return project


class FakeDocumentChunks:
    def __init__(self) -> None:
        self.rows: list[tuple[UUID, UUID, str]] = []
        self.refs: dict[UUID, tuple[UUID, str, int | None]] = {}

    async def for_indexing(
        self, project_id: UUID, owner_id: UUID
    ) -> list[tuple[UUID, UUID, str]]:
        return [row for row in self.rows if row[1] == project_id]

    async def references(
        self, project_id: UUID, owner_id: UUID, chunk_ids: list[UUID]
    ) -> dict[UUID, tuple[UUID, str, int | None]]:
        return {key: value for key, value in self.refs.items() if key in chunk_ids}


class FakeVectorStore:
    def __init__(self) -> None:
        self.upserted: list[ChunkVector] = []
        self.existing: set[UUID] = set()
        self.cleanups: list[tuple[UUID, list[UUID]]] = []
        self.matches: list[VectorMatch] = []
        self.modes: list[SearchMode] = []

    async def upsert(self, vectors: list[ChunkVector]) -> None:
        self.upserted.extend(vectors)

    async def existing_ids(self, *, project_id: UUID) -> set[UUID]:
        return self.existing

    async def delete_stale(self, *, project_id: UUID, keep: list[UUID]) -> None:
        self.cleanups.append((project_id, keep))

    async def search(
        self,
        *,
        project_id: UUID,
        query: str,
        limit: int = 10,
        mode: SearchMode = SearchMode.DENSE,
        hybrid_weight: float | None = None,
    ) -> list[VectorMatch]:
        self.modes.append(mode)
        return self.matches[:limit]


@pytest.fixture
def retrieval_client() -> TestClient:
    settings = Settings(jwt_secret_key="test-secret-key-at-least-32-characters-long")
    auth = AuthService(InMemoryUserRepository(), settings)
    projects = InMemoryProjectRepository()
    project_service = ProjectService(
        projects, stage_files=AsyncMock(), delete_vectors=Mock()
    )
    chunks = FakeDocumentChunks()
    store = FakeVectorStore()

    overrides = {
        get_auth_service: lambda: auth,
        get_project_service: lambda: project_service,
        get_retrieval_service: lambda: RetrievalService(
            chunks=chunks,
            store=store,
            projects=projects,
            settings=settings,
            release_connection=AsyncMock(),
        ),
    }

    previous = {key: app.dependency_overrides.get(key) for key in overrides}
    app.dependency_overrides.update(overrides)
    app.state.retrieval_fakes = {"chunks": chunks, "store": store}

    try:
        with TestClient(app) as client:
            yield client
    finally:
        for key, value in previous.items():
            if value is None:
                app.dependency_overrides.pop(key, None)
            else:
                app.dependency_overrides[key] = value


def authenticate(client: TestClient) -> str:
    password = "retrieval-test-password"
    registration = client.post(
        "/api/v1/auth/register",
        json={"email": "owner@example.com", "password": password},
    )
    assert registration.status_code == 201, registration.text
    login = client.post(
        "/api/v1/auth/login", json={"email": "owner@example.com", "password": password}
    )
    assert login.status_code == 200, login.text
    return login.json()["data"]["access_token"]


def create_project(client: TestClient, token: str) -> UUID:
    response = client.post(
        "/api/v1/projects",
        json={"name": "Retrieval project"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 201
    return UUID(response.json()["data"]["id"])


def test_project_access_precedes_chunk_and_vector_access() -> None:
    session = AsyncMock(spec=AsyncSession)
    session.scalar.return_value = None  # No project owned by this user.
    store = FakeVectorStore()
    indexing = get_embedding_service(session, store)
    retrieval = get_retrieval_service(session, store, Settings())
    project_id, owner_id = uuid4(), uuid4()

    with pytest.raises(ProjectNotFoundError):
        asyncio.run(indexing.build_for_project(project_id, owner_id))
    with pytest.raises(ProjectNotFoundError):
        asyncio.run(retrieval.search(project_id, owner_id, SearchRequest(query="test")))

    session.execute.assert_not_awaited()
    assert not store.upserted
    assert not store.cleanups


def test_build_keeps_only_the_chunks_that_exist_after_the_upsert() -> None:
    project_id = uuid4()
    replaced, current = uuid4(), uuid4()
    chunks = AsyncMock()
    # The document is reprocessed while its first chunks are being embedded.
    chunks.for_indexing.side_effect = [
        [(replaced, project_id, "old")],
        [(current, project_id, "new")],
    ]
    store = FakeVectorStore()
    service = EmbeddingService(
        chunks=chunks, store=store, projects=AsyncMock(), release_connection=AsyncMock()
    )

    assert asyncio.run(service.build_for_project(project_id, uuid4())).chunks == 1

    assert store.cleanups == [(project_id, [current])]


def test_build_cleans_up_a_project_without_chunks() -> None:
    project_id = uuid4()
    store = FakeVectorStore()
    service = EmbeddingService(
        chunks=FakeDocumentChunks(),
        store=store,
        projects=AsyncMock(),
        release_connection=AsyncMock(),
    )

    assert asyncio.run(service.build_for_project(project_id, uuid4())).chunks == 0

    assert store.cleanups == [(project_id, [])]
    assert not store.modes


@pytest.mark.parametrize(
    ("options", "embedded", "skipped"),
    [
        ({}, ["new"], 1),
        ({"mode": "pending"}, ["new"], 1),
        ({"mode": "all"}, ["old", "new"], 0),
    ],
)
def test_build_embeds_only_new_chunks_unless_all_is_requested(
    options: dict[str, str], embedded: list[str], skipped: int
) -> None:
    project_id, old, new = uuid4(), uuid4(), uuid4()
    chunks, store = FakeDocumentChunks(), FakeVectorStore()
    chunks.rows = [(old, project_id, "old"), (new, project_id, "new")]
    store.existing = {old}
    service = EmbeddingService(
        chunks=chunks,
        store=store,
        projects=AsyncMock(),
        release_connection=AsyncMock(),
    )

    data = asyncio.run(service.build_for_project(project_id, uuid4(), **options))

    assert (data.chunks, data.skipped) == (len(embedded), skipped)
    assert [vector.content for vector in store.upserted] == embedded
    # Skipped chunks are still current, so their vectors must be kept.
    assert store.cleanups == [(project_id, [old, new])]


def test_pgvector_rejects_an_incompatible_model_before_a_search(
    retrieval_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = authenticate(retrieval_client)
    project_id = create_project(retrieval_client, token)

    # Exercise the real store dependency, without a database or external model.
    monkeypatch.delitem(app.dependency_overrides, get_retrieval_service)
    settings = Settings(
        database_url="postgresql+asyncpg:///test",
        vector_store_backend="pgvector",
        embeddings_dimension=None,
    )
    monkeypatch.setattr(app.state.model_runtime, "settings", settings)
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setitem(app.dependency_overrides, get_db_session, lambda: AsyncMock())
    embeddings = Mock()
    embeddings.embed_query.return_value = [0.1] * 1024
    monkeypatch.setattr(app.state.model_runtime, "get_embeddings", lambda: embeddings)

    response = retrieval_client.post(
        f"/api/v1/projects/{project_id}/search",
        headers={"Authorization": f"Bearer {token}"},
        json={"query": "test"},
    )

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "ai_model_dimension_mismatch"
    assert "1024" in response.json()["message"]
    assert "vector(384)" in response.json()["message"]
    assert not hasattr(app.state, "vector_store")


def test_search_returns_only_the_projects_matches(retrieval_client: TestClient) -> None:
    token = authenticate(retrieval_client)
    project_id = create_project(retrieval_client, token)
    chunk_id, document_id = uuid4(), uuid4()
    fakes = retrieval_client.app.state.retrieval_fakes
    fakes["chunks"].refs[chunk_id] = (document_id, "report.pdf", 12)
    fakes["store"].matches = [
        VectorMatch(chunk_id=chunk_id, content="matched text", score=0.875)
    ]

    response = retrieval_client.post(
        f"/api/v1/projects/{project_id}/search",
        json={"query": "find me", "limit": 5},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["count"] == 1
    assert data["hits"] == [
        {
            "chunk_id": str(chunk_id),
            "document_id": str(document_id),
            "filename": "report.pdf",
            "page": 12,
            "score": 0.875,
            "content": "matched text",
        }
    ]


def test_search_hides_projects_the_user_does_not_own(
    retrieval_client: TestClient,
) -> None:
    token = authenticate(retrieval_client)

    response = retrieval_client.post(
        f"/api/v1/projects/{uuid4()}/search",
        json={"query": "find me"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 404


def test_search_rejects_an_empty_query(retrieval_client: TestClient) -> None:
    token = authenticate(retrieval_client)
    project_id = create_project(retrieval_client, token)

    response = retrieval_client.post(
        f"/api/v1/projects/{project_id}/search",
        json={"query": ""},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 422


def test_search_defaults_to_dense_and_accepts_hybrid(
    retrieval_client: TestClient,
) -> None:
    token = authenticate(retrieval_client)
    project_id = create_project(retrieval_client, token)
    fakes = retrieval_client.app.state.retrieval_fakes

    for body in ({"query": "find me"}, {"query": "find me", "mode": "hybrid"}):
        response = retrieval_client.post(
            f"/api/v1/projects/{project_id}/search",
            json=body,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200

    assert fakes["store"].modes == [SearchMode.DENSE, SearchMode.HYBRID]


def test_search_rejects_an_unknown_mode(retrieval_client: TestClient) -> None:
    token = authenticate(retrieval_client)
    project_id = create_project(retrieval_client, token)

    response = retrieval_client.post(
        f"/api/v1/projects/{project_id}/search",
        json={"query": "find me", "mode": "sparse"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 422


class StubProjects:
    async def require_owner(self, project_id: UUID, owner_id: UUID) -> None:
        return None


def test_the_default_search_mode_comes_from_settings() -> None:
    store = FakeVectorStore()
    settings = Settings(search_mode="hybrid", hybrid_dense_weight=0.9)
    service = RetrievalService(
        chunks=FakeDocumentChunks(),
        store=store,
        projects=StubProjects(),  # type: ignore[arg-type]
        settings=settings,
        release_connection=AsyncMock(),
    )

    asyncio.run(service.search(uuid4(), uuid4(), SearchRequest(query="find me")))

    assert store.modes == [SearchMode.HYBRID]


def test_a_request_mode_overrides_the_settings_default() -> None:
    store = FakeVectorStore()
    settings = Settings(search_mode="hybrid")
    service = RetrievalService(
        chunks=FakeDocumentChunks(),
        store=store,
        projects=StubProjects(),  # type: ignore[arg-type]
        settings=settings,
        release_connection=AsyncMock(),
    )

    asyncio.run(
        service.search(uuid4(), uuid4(), SearchRequest(query="find me", mode="dense"))
    )

    assert store.modes == [SearchMode.DENSE]


def test_the_connection_is_free_while_the_store_and_the_model_work() -> None:
    """Holding it there lets concurrent requests exhaust the pool."""
    events: list[str] = []
    project_id, chunk_id = uuid4(), uuid4()

    def record(name: str, result: object = None) -> AsyncMock:
        async def call(*_: object, **__: object) -> object:
            events.append(name)
            return result

        return AsyncMock(side_effect=call)

    projects = Mock(require_owner=record("db"))
    chunks = Mock(
        for_indexing=record("db", [(chunk_id, project_id, "text")]),
        references=record("db", {}),
    )
    store = Mock(
        existing_ids=record("store", set()),
        upsert=record("store"),
        delete_stale=record("store"),
        search=record("store", []),
    )
    release = record("release")
    indexing = EmbeddingService(
        chunks=chunks, store=store, projects=projects, release_connection=release
    )
    retrieval = RetrievalService(
        chunks=chunks,
        store=store,
        projects=projects,
        settings=Settings(),
        release_connection=release,
    )

    asyncio.run(indexing.build_for_project(project_id, uuid4()))
    assert events == [
        *("db", "db", "release", "store", "store"),
        *("db", "release", "store"),
    ]

    events.clear()
    asyncio.run(retrieval.search(project_id, uuid4(), SearchRequest(query="q")))
    assert events == ["db", "release", "store", "db", "release"]
