from fastapi import APIRouter, status

from app.api.responses import ApiResponse
from app.modules.auth.deps import AuthServiceDep, CurrentUserDep
from app.modules.auth.schemas import (
    AccessTokenData,
    LoginRequest,
    RegisterRequest,
    UserData,
)

router = APIRouter()


@router.post(
    "/register",
    response_model=ApiResponse[UserData],
    status_code=status.HTTP_201_CREATED,
    summary="Create an account",
    description=(
        "Registers a user with a unique email and a password of 12–128 characters."  # noqa: RUF001
    ),
)
async def register(
    payload: RegisterRequest,
    service: AuthServiceDep,
) -> ApiResponse[UserData]:
    user = await service.register(payload)
    return ApiResponse(
        success=True,
        message="Account created successfully.",
        data=user,
    )


@router.post(
    "/login",
    response_model=ApiResponse[AccessTokenData],
    summary="Log in",
    description="Verifies account credentials and returns a bearer access token.",
)
async def login(
    payload: LoginRequest,
    service: AuthServiceDep,
) -> ApiResponse[AccessTokenData]:
    token_data = await service.login(payload)
    return ApiResponse(
        success=True,
        message="Login successful.",
        data=token_data,
    )


@router.get(
    "/me",
    response_model=ApiResponse[UserData],
    summary="Get the current account",
    description="Requires a valid bearer token and never returns the password hash.",
)
async def current_user(user: CurrentUserDep) -> ApiResponse[UserData]:
    return ApiResponse(
        success=True,
        message="Current user retrieved successfully.",
        data=user,
    )
