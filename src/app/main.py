from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.ai.model_runtime import ModelRuntime
from app.api.v1.router import api_router
from app.config.settings import get_settings
from app.exceptions import AppError
from app.exceptions.handlers import (
    app_error_handler,
    http_error_handler,
    request_validation_handler,
    unexpected_error_handler,
)
from app.schemas.responses import ApiResponse, HealthData

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model_runtime = ModelRuntime(settings)
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    debug=settings.debug,
    lifespan=lifespan,
    openapi_tags=[
        {
            "name": "Authentication",
            "description": "Create accounts, authenticate, and inspect the current account.",
        },
        {
            "name": "Projects",
            "description": "Manage the authenticated user's projects and list project documents.",
        },
        {
            "name": "Documents",
            "description": "Upload validated source documents and inspect their metadata.",
        },
        {
            "name": "Processing",
            "description": (
                "Process project documents incrementally or rebuild the current "
                "processing result using the selected mode; inspect the current chunks."
            ),
        },
        {
            "name": "Retrieval",
            "description": (
                "Build the chunk embeddings of a project and search its chunks "
                "by meaning."
            ),
        },
        {
            "name": "Embeddings",
            "description": "Debug endpoint for inspecting model embeddings.",
        },
        {
            "name": "Chat",
            "description": (
                "Answer questions from a project's documents, and try the "
                "configured chat model directly. The direct endpoints require DEBUG."
            ),
        },
        {
            "name": "System",
            "description": "Service welcome and health-check endpoints.",
        },
    ],
)

app.add_exception_handler(AppError, app_error_handler)  # type: ignore[arg-type]
app.add_exception_handler(StarletteHTTPException, http_error_handler)  # type: ignore[arg-type]
app.add_exception_handler(RequestValidationError, request_validation_handler)  # type: ignore[arg-type]
app.add_exception_handler(Exception, unexpected_error_handler)

app.include_router(api_router, prefix=settings.api_v1_prefix)


@app.get(
    "/",
    response_model=ApiResponse[dict[str, str]],
    tags=["System"],
    summary="API welcome",
    description="Returns the API name and version.",
)
async def root() -> ApiResponse[dict[str, str]]:
    return ApiResponse(
        success=True,
        message="Welcome to the Mini-RAG API.",
        data={"name": settings.app_name, "version": settings.app_version},
    )


@app.get(
    "/health",
    response_model=ApiResponse[HealthData],
    tags=["System"],
    summary="Check API health",
    description="Confirms the HTTP service is responding; it does not test database connectivity.",
)
async def health() -> ApiResponse[HealthData]:
    return ApiResponse(
        success=True,
        message="Service is healthy.",
        data=HealthData(status="ok"),
    )
