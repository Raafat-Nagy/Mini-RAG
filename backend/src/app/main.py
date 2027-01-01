from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.ai.model_runtime import ModelRuntime
from app.api.body_limit import BodyLimitMiddleware
from app.api.exception_handlers import (
    app_error_handler,
    http_error_handler,
    request_validation_handler,
    unexpected_error_handler,
)
from app.api.health import router as health_router
from app.api.responses import ApiResponse, HealthData
from app.api.v1.router import api_router
from app.config.settings import get_settings
from app.exceptions import AppError
from app.observability.logs import RequestLogMiddleware
from app.observability.tracing import tracing

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    app.state.model_runtime = ModelRuntime(settings)
    with tracing(settings):
        yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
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
            "name": "Jobs",
            "description": (
                "Follow the background jobs that process and index projects."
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
            "description": "Service welcome, health and readiness endpoints.",
        },
    ],
)

# A form holds the file and a little around it. The upload checks the file itself.
app.add_middleware(BodyLimitMiddleware, max_size=settings.max_upload_size + 1024 * 1024)
# Added last, so it runs first and logs the refused requests too.
app.add_middleware(RequestLogMiddleware)
app.add_exception_handler(AppError, app_error_handler)  # type: ignore[arg-type]
app.add_exception_handler(StarletteHTTPException, http_error_handler)  # type: ignore[arg-type]
app.add_exception_handler(RequestValidationError, request_validation_handler)  # type: ignore[arg-type]
app.add_exception_handler(Exception, unexpected_error_handler)

app.include_router(api_router, prefix=settings.api_v1_prefix)
app.include_router(health_router)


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
    description=(
        "Confirms the HTTP service is responding. /health/ready also tests the "
        "services it depends on."
    ),
)
async def health() -> ApiResponse[HealthData]:
    return ApiResponse(
        success=True,
        message="Service is healthy.",
        data=HealthData(status="ok"),
    )
