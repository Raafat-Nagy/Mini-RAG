import asyncio
from datetime import UTC, datetime
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.main import app
from app.modules.auth import service as service_module
from app.modules.auth.deps import get_auth_service
from app.modules.auth.models import User
from app.modules.auth.repository import DuplicateEmailError, UserRepository
from app.modules.auth.schemas import (
    AccessTokenData,
    LoginRequest,
    RegisterRequest,
    UserData,
)
from app.modules.auth.service import AuthService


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


@pytest.fixture
def auth_client():
    previous_override = app.dependency_overrides.get(get_auth_service)
    repository = InMemoryUserRepository()
    service = AuthService(
        repository,
        Settings(jwt_secret_key="test-secret-key-at-least-32-characters-long"),
    )
    app.dependency_overrides[get_auth_service] = lambda: service

    try:
        with TestClient(app) as client:
            yield client, repository
    finally:
        if previous_override is None:
            app.dependency_overrides.pop(get_auth_service, None)
        else:
            app.dependency_overrides[get_auth_service] = previous_override


def test_auth_service_returns_user_schema() -> None:
    service = AuthService(
        InMemoryUserRepository(),
        Settings(jwt_secret_key="test-secret-key-at-least-32-characters-long"),
    )

    credentials = LoginRequest(
        email="schema@example.com",
        password="a-long-test-password",
    )
    user = asyncio.run(
        service.register(
            RegisterRequest(
                email=credentials.email,
                password=credentials.password,
            )
        )
    )
    token = asyncio.run(service.login(credentials))
    current_user = asyncio.run(service.get_user_from_access_token(token.access_token))

    assert isinstance(user, UserData)
    assert isinstance(token, AccessTokenData)
    assert isinstance(current_user, UserData)


def test_register_hashes_password_and_does_not_return_hash(auth_client) -> None:
    client, repository = auth_client

    response = client.post(
        "/api/v1/auth/register",
        json={"email": "  Person@Example.com ", "password": "a-long-test-password"},
    )

    assert response.status_code == 201
    body = response.json()
    assert set(body) == {"success", "message", "data", "error"}
    assert body["success"] is True
    assert body["data"]["email"] == "person@example.com"
    assert "password_hash" not in body["data"]

    user = repository.users_by_email["person@example.com"]
    assert user.password_hash != "a-long-test-password"


def test_register_rejects_duplicate_email(auth_client) -> None:
    client, _ = auth_client
    payload = {"email": "person@example.com", "password": "a-long-test-password"}

    assert client.post("/api/v1/auth/register", json=payload).status_code == 201
    response = client.post("/api/v1/auth/register", json=payload)

    assert response.status_code == 409
    assert response.json()["error"] == {"code": "email_already_exists"}


def test_login_returns_bearer_token_and_me_resolves_user(auth_client) -> None:
    client, _ = auth_client
    credentials = {"email": "person@example.com", "password": "a-long-test-password"}
    client.post("/api/v1/auth/register", json=credentials)

    login = client.post("/api/v1/auth/login", json=credentials)
    assert login.status_code == 200
    token_data = login.json()["data"]
    assert token_data["token_type"] == "bearer"
    assert token_data["access_token"]

    me = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {token_data['access_token']}"},
    )
    assert me.status_code == 200
    assert me.json()["data"]["email"] == "person@example.com"


def test_login_rejects_wrong_password_with_generic_error(auth_client) -> None:
    client, _ = auth_client
    client.post(
        "/api/v1/auth/register",
        json={"email": "person@example.com", "password": "a-long-test-password"},
    )

    response = client.post(
        "/api/v1/auth/login",
        json={"email": "person@example.com", "password": "wrong-password"},
    )

    assert response.status_code == 401
    assert response.json()["error"] == {"code": "invalid_credentials"}


def test_an_unknown_email_gets_the_same_answer_and_the_same_work(
    auth_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = auth_client
    hasher = Mock(wraps=service_module._password_hasher)
    monkeypatch.setattr(service_module, "_password_hasher", hasher)

    # The second password is the one behind the stand-in hash.
    for password in ("wrong-password", "unknown"):
        response = client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": password},
        )
        assert response.status_code == 401
        assert response.json()["error"] == {"code": "invalid_credentials"}

    assert hasher.verify.call_count == 2


def test_me_requires_a_valid_access_token(auth_client) -> None:
    client, _ = auth_client

    missing = client.get("/api/v1/auth/me")
    invalid = client.get(
        "/api/v1/auth/me", headers={"Authorization": "Bearer not-a-jwt"}
    )

    assert missing.status_code == 401
    assert missing.json()["error"] == {"code": "unauthorized"}
    assert invalid.status_code == 401
    assert invalid.json()["error"] == {"code": "unauthorized"}
