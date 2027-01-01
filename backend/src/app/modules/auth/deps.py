from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.api.deps import DbSessionDep, SettingsDep
from app.modules.auth.public import UnauthorizedError, UserData
from app.modules.auth.repository import UserRepository
from app.modules.auth.service import AuthService

_bearer_scheme = HTTPBearer(auto_error=False)


def get_auth_service(
    session: DbSessionDep,
    settings: SettingsDep,
) -> AuthService:
    return AuthService(UserRepository(session), settings)


AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]


async def get_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)
    ],
    service: AuthServiceDep,
) -> UserData:
    if credentials is None:
        raise UnauthorizedError()
    return await service.get_user_from_access_token(credentials.credentials)


CurrentUserDep = Annotated[UserData, Depends(get_current_user)]
