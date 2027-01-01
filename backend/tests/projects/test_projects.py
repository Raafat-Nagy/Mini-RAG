import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.main import app
from app.modules.auth.deps import get_auth_service
from app.modules.auth.models import User
from app.modules.auth.repository import DuplicateEmailError, UserRepository
from app.modules.auth.service import AuthService
from app.modules.projects.deps import get_project_service
from app.modules.projects.models import Project
from app.modules.projects.repository import (
    DuplicateProjectNameError,
    ProjectRepository,
)
from app.modules.projects.schemas import ProjectCreate, ProjectData
from app.modules.projects.service import ProjectService
from app.pagination import PaginatedData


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
        projects.reverse()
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


@pytest.fixture
def project_client():
    previous_auth_override = app.dependency_overrides.get(get_auth_service)
    previous_project_override = app.dependency_overrides.get(get_project_service)

    auth_service = AuthService(
        InMemoryUserRepository(),
        Settings(jwt_secret_key="test-secret-key-at-least-32-characters-long"),
    )
    project_service = ProjectService(
        InMemoryProjectRepository(), stage_files=AsyncMock(), delete_vectors=Mock()
    )
    app.dependency_overrides[get_auth_service] = lambda: auth_service
    app.dependency_overrides[get_project_service] = lambda: project_service

    try:
        with TestClient(app) as client:
            yield client
    finally:
        if previous_auth_override is None:
            app.dependency_overrides.pop(get_auth_service, None)
        else:
            app.dependency_overrides[get_auth_service] = previous_auth_override
        if previous_project_override is None:
            app.dependency_overrides.pop(get_project_service, None)
        else:
            app.dependency_overrides[get_project_service] = previous_project_override


def test_project_service_returns_schemas() -> None:
    service = ProjectService(
        InMemoryProjectRepository(), stage_files=AsyncMock(), delete_vectors=Mock()
    )
    owner_id = uuid4()

    project = asyncio.run(service.create(ProjectCreate(name="Typed project"), owner_id))
    page = asyncio.run(service.list_for_owner(owner_id, limit=1, offset=0))

    assert isinstance(project, ProjectData)
    assert isinstance(page, PaginatedData)
    assert page.items == [project]


def create_user_token(client: TestClient, email: str) -> str:
    password = "project-test-password"
    registration = client.post(
        "/api/v1/auth/register", json={"email": email, "password": password}
    )
    assert registration.status_code == 201
    login = client.post(
        "/api/v1/auth/login", json={"email": email, "password": password}
    )
    assert login.status_code == 200
    return login.json()["data"]["access_token"]


def test_projects_are_created_and_listed_only_for_the_authenticated_owner(
    project_client: TestClient,
) -> None:
    first_token = create_user_token(project_client, "first@example.com")
    second_token = create_user_token(project_client, "second@example.com")

    created = project_client.post(
        "/api/v1/projects",
        json={"name": "  Research  ", "description": "Internal docs"},
        headers={"Authorization": f"Bearer {first_token}"},
    )

    assert created.status_code == 201
    project_data = created.json()["data"]
    assert project_data["name"] == "Research"
    assert project_data["description"] == "Internal docs"
    assert "owner_user_id" not in project_data

    first_list = project_client.get(
        "/api/v1/projects", headers={"Authorization": f"Bearer {first_token}"}
    )
    second_list = project_client.get(
        "/api/v1/projects", headers={"Authorization": f"Bearer {second_token}"}
    )

    first_page = first_list.json()["data"]
    assert [project["id"] for project in first_page["items"]] == [project_data["id"]]
    assert first_page["total"] == 1
    assert first_page["limit"] == 20
    assert first_page["offset"] == 0

    second_page = second_list.json()["data"]
    assert second_page["items"] == []
    assert second_page["total"] == 0


def test_project_detail_and_update_are_owner_scoped(project_client: TestClient) -> None:
    first_token = create_user_token(project_client, "detail-first@example.com")
    second_token = create_user_token(project_client, "detail-second@example.com")
    first_headers = {"Authorization": f"Bearer {first_token}"}
    second_headers = {"Authorization": f"Bearer {second_token}"}
    created = project_client.post(
        "/api/v1/projects",
        json={"name": "Before", "description": "Old description"},
        headers=first_headers,
    )
    project_id = created.json()["data"]["id"]

    detail = project_client.get(f"/api/v1/projects/{project_id}", headers=first_headers)
    hidden_detail = project_client.get(
        f"/api/v1/projects/{project_id}", headers=second_headers
    )
    updated = project_client.patch(
        f"/api/v1/projects/{project_id}",
        json={"name": "After", "description": None},
        headers=first_headers,
    )
    null_name = project_client.patch(
        f"/api/v1/projects/{project_id}",
        json={"name": None},
        headers=first_headers,
    )

    assert detail.status_code == 200
    assert detail.json()["data"]["name"] == "Before"
    assert hidden_detail.status_code == 404
    assert hidden_detail.json()["error"] == {"code": "not_found"}
    assert updated.status_code == 200
    assert updated.json()["data"]["name"] == "After"
    assert updated.json()["data"]["description"] is None
    assert null_name.status_code == 422
    assert null_name.json()["error"] == {"code": "validation_error"}


def test_project_update_name_is_optional_but_non_nullable_in_openapi() -> None:
    schema = app.openapi()["components"]["schemas"]["ProjectUpdate"]
    properties = schema["properties"]

    assert "name" not in schema.get("required", [])
    assert properties["name"]["type"] == "string"
    assert "anyOf" in properties["description"]
    assert {"type": "null"} in properties["description"]["anyOf"]


def test_project_listing_paginates_results_and_validates_query_limits(
    project_client: TestClient,
) -> None:
    token = create_user_token(project_client, "pages@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    for index in range(5):
        response = project_client.post(
            "/api/v1/projects",
            json={"name": f"Project {index}"},
            headers=headers,
        )
        assert response.status_code == 201

    first_page = project_client.get(
        "/api/v1/projects?limit=2&offset=1", headers=headers
    )
    assert first_page.status_code == 200
    first_page_data = first_page.json()["data"]
    assert [item["name"] for item in first_page_data["items"]] == [
        "Project 3",
        "Project 2",
    ]
    assert first_page_data["total"] == 5
    assert first_page_data["limit"] == 2
    assert first_page_data["offset"] == 1

    second_page = project_client.get(
        "/api/v1/projects?limit=2&offset=3", headers=headers
    )
    assert [item["name"] for item in second_page.json()["data"]["items"]] == [
        "Project 1",
        "Project 0",
    ]
    assert second_page.json()["data"]["total"] == 5

    too_many = project_client.get("/api/v1/projects?limit=101", headers=headers)
    negative_offset = project_client.get("/api/v1/projects?offset=-1", headers=headers)
    assert too_many.status_code == 422
    assert negative_offset.status_code == 422


def test_project_name_is_unique_per_owner_and_owner_id_is_not_client_input(
    project_client: TestClient,
) -> None:
    first_token = create_user_token(project_client, "first@example.com")
    second_token = create_user_token(project_client, "second@example.com")
    payload = {"name": "Shared name"}

    first = project_client.post(
        "/api/v1/projects",
        json=payload,
        headers={"Authorization": f"Bearer {first_token}"},
    )
    duplicate = project_client.post(
        "/api/v1/projects",
        json=payload,
        headers={"Authorization": f"Bearer {first_token}"},
    )
    second_owner = project_client.post(
        "/api/v1/projects",
        json=payload,
        headers={"Authorization": f"Bearer {second_token}"},
    )
    forged_owner = project_client.post(
        "/api/v1/projects",
        json={
            "name": "Forged",
            "owner_user_id": "00000000-0000-0000-0000-000000000000",
        },
        headers={"Authorization": f"Bearer {first_token}"},
    )

    assert first.status_code == 201
    assert duplicate.status_code == 409
    assert duplicate.json()["error"] == {"code": "project_already_exists"}
    assert second_owner.status_code == 201
    assert forged_owner.status_code == 422
