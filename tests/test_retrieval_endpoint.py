import asyncio
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.deps import (
    get_auth_service,
    get_embedding_service,
    get_project_service,
    get_retrieval_service,
)
from app.config.settings import Settings
from app.infrastructure.vector_db.base import ChunkVector, SearchMode, VectorMatch
from app.main import app
from app.models.project import Project
from app.models.user import User
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.project_repository import (
    DuplicateProjectNameError,
    ProjectRepository,
)
from app.repositories.user_repository import DuplicateEmailError, UserRepository
from app.schemas.search import SearchRequest
from app.services.auth_service import AuthService
from app.services.embedding_service import EmbeddingService
from app.services.project_service import ProjectService
from app.services.retrieval_service import RetrievalService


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


class FakeChunkRepository(ChunkRepository):
    def __init__(self) -> None:
        self.rows: list[tuple[UUID, UUID, str]] = []
        self.refs: dict[UUID, tuple[UUID, str]] = {}

    async def list_for_project(
        self, *, project_id: UUID, owner_user_id: UUID
    ) -> list[tuple[UUID, UUID, str]]:
        return [row for row in self.rows if row[1] == project_id]

    async def document_refs(
        self, chunk_ids: list[UUID]
    ) -> dict[UUID, tuple[UUID, str]]:
        return {key: value for key, value in self.refs.items() if key in chunk_ids}


class FakeVectorStore:
    def __init__(self) -> None:
        self.upserted: list[ChunkVector] = []
        self.matches: list[VectorMatch] = []
        self.modes: list[SearchMode] = []

    async def upsert(self, vectors: list[ChunkVector]) -> None:
        self.upserted.extend(vectors)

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


class FakeRuntime:
    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def get_embeddings_dimension(self) -> int:
        return self.dimension


@pytest.fixture
def retrieval_client() -> TestClient:
    settings = Settings(jwt_secret_key="test-secret-key-at-least-32-characters-long")
    auth = AuthService(InMemoryUserRepository(), settings)
    projects = ProjectService(InMemoryProjectRepository())
    chunks = FakeChunkRepository()
    store = FakeVectorStore()
    runtime = FakeRuntime()

    overrides = {
        get_auth_service: lambda: auth,
        get_project_service: lambda: projects,
        get_embedding_service: lambda: EmbeddingService(
            chunks=chunks, store=store, runtime=runtime, projects=projects
        ),
        get_retrieval_service: lambda: RetrievalService(
            chunks=chunks, store=store, projects=projects, settings=settings
        ),
    }

    previous = {key: app.dependency_overrides.get(key) for key in overrides}
    app.dependency_overrides.update(overrides)
    app.state.retrieval_fakes = {"chunks": chunks, "store": store, "runtime": runtime}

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


def test_building_embeddings_writes_the_project_chunks(
    retrieval_client: TestClient,
) -> None:
    token = authenticate(retrieval_client)
    project_id = create_project(retrieval_client, token)
    chunk_id = uuid4()
    fakes = retrieval_client.app.state.retrieval_fakes
    fakes["chunks"].rows.append((chunk_id, project_id, "chunk text"))

    response = retrieval_client.post(
        f"/api/v1/projects/{project_id}/embeddings",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["data"] == {"project_id": str(project_id), "chunks": 1}
    assert [vector.chunk_id for vector in fakes["store"].upserted] == [chunk_id]
    assert fakes["store"].upserted[0].content == "chunk text"


def test_building_embeddings_rejects_a_dimension_mismatch(
    retrieval_client: TestClient,
) -> None:
    token = authenticate(retrieval_client)
    project_id = create_project(retrieval_client, token)
    retrieval_client.app.state.retrieval_fakes["runtime"].dimension = 1024

    response = retrieval_client.post(
        f"/api/v1/projects/{project_id}/embeddings",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "ai_model_dimension_mismatch"


def test_search_returns_only_the_projects_matches(retrieval_client: TestClient) -> None:
    token = authenticate(retrieval_client)
    project_id = create_project(retrieval_client, token)
    chunk_id, document_id = uuid4(), uuid4()
    fakes = retrieval_client.app.state.retrieval_fakes
    fakes["chunks"].refs[chunk_id] = (document_id, "report.pdf")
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
    async def get_for_owner(self, project_id: UUID, owner_id: UUID) -> None:
        return None


def test_the_default_search_mode_comes_from_settings() -> None:
    store = FakeVectorStore()
    settings = Settings(search_mode="hybrid", hybrid_dense_weight=0.9)
    service = RetrievalService(
        chunks=FakeChunkRepository(),
        store=store,
        projects=StubProjects(),  # type: ignore[arg-type]
        settings=settings,
    )

    asyncio.run(service.search(uuid4(), uuid4(), SearchRequest(query="find me")))

    assert store.modes == [SearchMode.HYBRID]


def test_a_request_mode_overrides_the_settings_default() -> None:
    store = FakeVectorStore()
    settings = Settings(search_mode="hybrid")
    service = RetrievalService(
        chunks=FakeChunkRepository(),
        store=store,
        projects=StubProjects(),  # type: ignore[arg-type]
        settings=settings,
    )

    asyncio.run(
        service.search(uuid4(), uuid4(), SearchRequest(query="find me", mode="dense"))
    )

    assert store.modes == [SearchMode.DENSE]
