from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api.deps import (
    get_auth_service,
    get_project_service,
    get_rag_service,
)
from app.config.settings import Settings
from app.infrastructure.vector_db.base import SearchMode, VectorMatch
from app.main import app
from app.models.project import Project
from app.models.user import User
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.project_repository import (
    DuplicateProjectNameError,
    ProjectRepository,
)
from app.repositories.user_repository import DuplicateEmailError, UserRepository
from app.services.auth_service import AuthService
from app.services.project_service import ProjectService
from app.services.rag_service import MIN_SCORE, NO_ANSWER, RagService
from app.services.retrieval_service import RetrievalService

SETTINGS = Settings(
    jwt_secret_key="test-secret-key-at-least-32-characters-long",
    chat_model="test-chat-model",
)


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
        self.refs: dict[UUID, tuple[UUID, str]] = {}

    async def list_for_project(
        self, *, project_id: UUID, owner_user_id: UUID
    ) -> list[tuple[UUID, UUID, str]]:
        return []

    async def document_refs(
        self, chunk_ids: list[UUID]
    ) -> dict[UUID, tuple[UUID, str]]:
        return {key: value for key, value in self.refs.items() if key in chunk_ids}


class FakeVectorStore:
    def __init__(self) -> None:
        self.matches: list[VectorMatch] = []
        self.dense: dict[UUID, float] = {}
        self.search_calls: list[dict[str, Any]] = []
        self.dense_calls: list[dict[str, Any]] = []

    async def upsert(self, vectors: Any) -> None:  # pragma: no cover - unused here
        raise NotImplementedError

    async def search(
        self,
        *,
        project_id: UUID,
        query: str,
        limit: int = 10,
        mode: SearchMode = SearchMode.DENSE,
        hybrid_weight: float | None = None,
    ) -> list[VectorMatch]:
        self.search_calls.append(
            {"project_id": project_id, "query": query, "limit": limit, "mode": mode}
        )
        return self.matches[:limit]

    async def score_dense(
        self, *, project_id: UUID, query: str, chunk_ids: list[UUID]
    ) -> dict[UUID, float]:
        self.dense_calls.append(
            {"project_id": project_id, "query": query, "chunk_ids": chunk_ids}
        )
        return {key: value for key, value in self.dense.items() if key in chunk_ids}


class FakeChatModel:
    def __init__(
        self, content: str = "An answer.", usage: dict[str, int] | None = None
    ) -> None:
        self.content = content
        self.usage = usage
        self.calls: list[list[Any]] = []

    async def ainvoke(self, messages: list[Any], **kwargs: Any) -> AIMessage:
        self.calls.append(messages)
        return AIMessage(
            content=self.content,
            usage_metadata=self.usage,  # type: ignore[arg-type]
        )


def build_hit(score: float, filename: str, content: str) -> VectorMatch:
    return VectorMatch(chunk_id=uuid4(), content=content, score=score)


@pytest.fixture
def rag_client() -> TestClient:
    auth = AuthService(InMemoryUserRepository(), SETTINGS)
    projects = ProjectService(InMemoryProjectRepository())
    chunks = FakeChunkRepository()
    store = FakeVectorStore()
    chat_model = FakeChatModel(
        content="Shipping is free inside Cairo.",
        usage={"input_tokens": 120, "output_tokens": 12, "total_tokens": 132},
    )

    overrides = {
        get_auth_service: lambda: auth,
        get_project_service: lambda: projects,
        get_rag_service: lambda: RagService(
            retrieval=RetrievalService(
                chunks=chunks, store=store, projects=projects, settings=SETTINGS
            ),
            chat_model=chat_model,  # type: ignore[arg-type]
            settings=SETTINGS,
        ),
    }

    previous = {key: app.dependency_overrides.get(key) for key in overrides}
    app.dependency_overrides.update(overrides)
    app.state.rag_fakes = {"chunks": chunks, "store": store, "chat": chat_model}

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
    password = "rag-test-password"
    registration = client.post(
        "/api/v1/auth/register", json={"email": "rag@example.com", "password": password}
    )
    assert registration.status_code == 201, registration.text
    login = client.post(
        "/api/v1/auth/login", json={"email": "rag@example.com", "password": password}
    )
    assert login.status_code == 200, login.text
    return login.json()["data"]["access_token"]


def create_project(client: TestClient, token: str) -> UUID:
    response = client.post(
        "/api/v1/projects",
        json={"name": "RAG project"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 201
    return UUID(response.json()["data"]["id"])


def ask(client: TestClient, token: str, project_id: UUID, **body: Any) -> Any:
    return client.post(
        f"/api/v1/projects/{project_id}/chat",
        json={"message": "How much is shipping?", **body},
        headers={"Authorization": f"Bearer {token}"},
    )


def test_rag_answers_from_several_excerpts(rag_client: TestClient) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    first = build_hit(0.83, "shipping.pdf", "Free shipping inside Cairo.")
    second = build_hit(0.79, "delivery.pdf", "Delivery takes two to five days.")
    fakes["store"].matches = [first, second]
    fakes["chunks"].refs[first.chunk_id] = (uuid4(), "shipping.pdf")
    fakes["chunks"].refs[second.chunk_id] = (uuid4(), "delivery.pdf")

    response = ask(rag_client, token, project_id, limit=2)

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["answer"] == "Shipping is free inside Cairo."
    assert [source["filename"] for source in data["sources"]] == [
        "shipping.pdf",
        "delivery.pdf",
    ]
    assert data["usage"] == {
        "input_tokens": 120,
        "output_tokens": 12,
        "total_tokens": 132,
    }
    assert data["model"] == "test-chat-model"

    prompt = fakes["chat"].calls[0]
    assert "You answer questions using only excerpts" in prompt[0].content
    human = prompt[1].content
    assert "Free shipping inside Cairo." in human
    assert "Delivery takes two to five days." in human
    assert "[1] (shipping.pdf)" in human
    assert "[2] (delivery.pdf)" in human
    assert "Question: How much is shipping?" in human


def test_rag_skips_the_model_when_nothing_is_relevant(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    fakes["store"].matches = [build_hit(MIN_SCORE - 0.1, "shipping.pdf", "Unrelated.")]

    response = ask(rag_client, token, project_id)

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["answer"] == NO_ANSWER
    assert data["sources"] == []
    assert data["usage"] is None
    assert fakes["chat"].calls == []


def test_rag_returns_no_sources_when_the_project_has_no_vectors(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)

    response = ask(rag_client, token, project_id)

    assert response.status_code == 200
    assert response.json()["data"]["sources"] == []


def test_rag_passes_the_limit_to_the_search(rag_client: TestClient) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)

    ask(rag_client, token, project_id, limit=7)

    assert rag_client.app.state.rag_fakes["store"].search_calls[-1]["limit"] == 7


def test_rag_hides_projects_the_user_does_not_own(rag_client: TestClient) -> None:
    token = authenticate(rag_client)

    response = ask(rag_client, token, uuid4())

    assert response.status_code == 404


def test_rag_rejects_an_empty_message(rag_client: TestClient) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)

    response = rag_client.post(
        f"/api/v1/projects/{project_id}/chat",
        json={"message": ""},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 422


def test_hybrid_chat_keeps_only_the_dense_relevant_excerpts(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    close, far = (
        build_hit(1.0, "shipping.pdf", "Free shipping inside Cairo."),
        build_hit(0.6, "noise.txt", "Unrelated text."),
    )
    fakes["store"].matches = [close, far]
    for hit in (close, far):
        fakes["chunks"].refs[hit.chunk_id] = (uuid4(), "shipping.pdf")
    fakes["store"].dense = {close.chunk_id: 0.74, far.chunk_id: 0.05}

    response = ask(rag_client, token, project_id, mode="hybrid")

    assert response.status_code == 200
    data = response.json()["data"]
    assert [source["chunk_id"] for source in data["sources"]] == [str(close.chunk_id)]
    prompt = fakes["chat"].calls[0][1].content
    assert "Free shipping inside Cairo." in prompt
    assert "Unrelated text." not in prompt
    assert fakes["store"].dense_calls[0]["chunk_ids"] == [
        close.chunk_id,
        far.chunk_id,
    ]


def test_hybrid_chat_answers_nothing_when_dense_evidence_is_weak(
    rag_client: TestClient,
) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    best = build_hit(1.0, "noise.txt", "Nothing to do with the question.")
    fakes["store"].matches = [best]
    fakes["chunks"].refs[best.chunk_id] = (uuid4(), "noise.txt")
    fakes["store"].dense = {best.chunk_id: MIN_SCORE - 0.05}

    response = ask(rag_client, token, project_id, mode="hybrid")

    data = response.json()["data"]
    assert data["answer"] == NO_ANSWER
    assert data["sources"] == []
    assert fakes["chat"].calls == []


def test_dense_chat_does_not_ask_for_dense_scores(rag_client: TestClient) -> None:
    token = authenticate(rag_client)
    project_id = create_project(rag_client, token)
    fakes = rag_client.app.state.rag_fakes
    hit = build_hit(0.8, "shipping.pdf", "Free shipping.")
    fakes["store"].matches = [hit]
    fakes["chunks"].refs[hit.chunk_id] = (uuid4(), "shipping.pdf")

    ask(rag_client, token, project_id)

    assert fakes["store"].dense_calls == []
    assert fakes["store"].search_calls[0]["mode"] == SearchMode.DENSE
