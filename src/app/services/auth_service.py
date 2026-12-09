from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt
from jwt.exceptions import InvalidTokenError
from pwdlib import PasswordHash

from app.config.settings import Settings
from app.exceptions.auth import (
    AuthenticationNotConfiguredError,
    EmailAlreadyExistsError,
    InvalidCredentialsError,
    UnauthorizedError,
)
from app.models.user import User
from app.repositories.user_repository import DuplicateEmailError, UserRepository
from app.schemas.auth import AccessTokenData, LoginRequest, RegisterRequest, UserData

_password_hasher = PasswordHash.recommended()


class AuthService:
    """Application logic for registration, login, and access-token checks."""

    def __init__(self, users: UserRepository, settings: Settings) -> None:
        self.users = users
        self.settings = settings

    async def register(self, payload: RegisterRequest) -> UserData:
        normalized_email = str(payload.email).strip().lower()
        if await self.users.get_by_email(normalized_email) is not None:
            raise EmailAlreadyExistsError()

        user = User(
            email=normalized_email,
            password_hash=_password_hasher.hash(payload.password),
        )
        try:
            created_user = await self.users.create(user)
            return UserData.model_validate(created_user)
        except DuplicateEmailError as exc:
            # Handle the race where two requests register the same address at once.
            raise EmailAlreadyExistsError() from exc

    async def login(self, payload: LoginRequest) -> AccessTokenData:
        normalized_email = str(payload.email).strip().lower()
        user = await self.users.get_by_email(normalized_email)
        if user is None or not _password_hasher.verify(
            payload.password, user.password_hash
        ):
            raise InvalidCredentialsError()

        return AccessTokenData(access_token=self._create_access_token(user.id))

    async def get_user_from_access_token(self, token: str) -> UserData:
        try:
            payload = jwt.decode(
                token,
                self._jwt_secret(),
                algorithms=["HS256"],
                options={"require": ["exp", "sub"]},
            )
            user_id = UUID(payload["sub"])
        except (InvalidTokenError, KeyError, TypeError, ValueError) as exc:
            raise UnauthorizedError() from exc

        user = await self.users.get_by_id(user_id)
        if user is None:
            raise UnauthorizedError()
        return UserData.model_validate(user)

    def _create_access_token(self, user_id: UUID) -> str:
        expires_at = datetime.now(UTC) + timedelta(
            minutes=self.settings.jwt_access_token_expire_minutes
        )
        return jwt.encode(
            {"sub": str(user_id), "exp": expires_at},
            self._jwt_secret(),
            algorithm="HS256",
        )

    def _jwt_secret(self) -> str:
        secret = self.settings.jwt_secret_key
        if secret is None:
            raise AuthenticationNotConfiguredError()
        return secret.get_secret_value()
