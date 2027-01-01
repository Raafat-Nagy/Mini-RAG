"""Readiness: whether the services the API depends on can be reached."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from redis.asyncio import Redis
from sqlalchemy import text

from app.ai.deps import ModelRuntimeDep
from app.ai.model_runtime import ModelRuntime
from app.api.deps import SettingsDep
from app.api.responses import ApiError, ApiResponse
from app.config.settings import Settings
from app.db.session import get_engine
from app.exceptions.common import ErrorCode
from app.exceptions.infrastructure import DatabaseNotConfiguredError
from app.modules.rag.public import check_qdrant

logger = logging.getLogger(__name__)
CHECK_TIMEOUT_SECONDS = 5

Check = Callable[[], Awaitable[object]]


class ReadinessData(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, Literal["ok", "failed"]]


async def _database(settings: Settings) -> None:
    if not settings.database_url:
        raise DatabaseNotConfiguredError()
    async with get_engine(settings.database_url).connect() as connection:
        await connection.execute(text("SELECT 1"))


async def _redis(settings: Settings) -> None:
    client = Redis.from_url(
        settings.redis_url,
        socket_connect_timeout=CHECK_TIMEOUT_SECONDS,
        socket_timeout=CHECK_TIMEOUT_SECONDS,
    )
    try:
        await client.ping()
    finally:
        await client.aclose()


async def _embeddings(runtime: ModelRuntime) -> None:
    # A real request: the model server can be up while the model is not loaded.
    await asyncio.to_thread(runtime.get_embeddings().embed_query, "ready")


def get_readiness_checks(
    settings: SettingsDep, runtime: ModelRuntimeDep
) -> dict[str, Check]:
    checks: dict[str, Check] = {
        "database": lambda: _database(settings),
        "redis": lambda: _redis(settings),
        "embeddings": lambda: _embeddings(runtime),
    }
    if settings.vector_store_backend == "qdrant":
        checks["qdrant"] = lambda: check_qdrant(settings, CHECK_TIMEOUT_SECONDS)
    return checks


async def _passes(name: str, check: Check) -> bool:
    try:
        await asyncio.wait_for(check(), CHECK_TIMEOUT_SECONDS)
    except Exception:
        # The reason stays in the log: it can hold hosts and credentials.
        logger.warning("Readiness check '%s' failed.", name, exc_info=True)
        return False
    return True


router = APIRouter(tags=["System"])


@router.get(
    "/health/ready",
    response_model=ApiResponse[ReadinessData],
    responses={503: {"model": ApiResponse[ReadinessData]}},
    summary="Check that the API can serve requests",
    description=(
        "Checks PostgreSQL, Redis, the embeddings model and, when it is the "
        "vector store, Qdrant, each within "
        f"{CHECK_TIMEOUT_SECONDS} seconds. Returns 503 and names the failed "
        "checks when one of them cannot be reached; /health only confirms that "
        "the process responds."
    ),
)
async def ready(
    checks: Annotated[dict[str, Check], Depends(get_readiness_checks)],
) -> JSONResponse:
    passed = await asyncio.gather(
        *(_passes(name, check) for name, check in checks.items())
    )
    results: dict[str, Literal["ok", "failed"]] = {
        name: "ok" if ok else "failed" for name, ok in zip(checks, passed, strict=True)
    }
    is_ready = all(passed)
    body = ApiResponse[ReadinessData](
        success=is_ready,
        message="Service is ready." if is_ready else "Service is not ready.",
        data=ReadinessData(status="ready" if is_ready else "not_ready", checks=results),
        error=None if is_ready else ApiError(code=ErrorCode.NOT_READY.value),
    )
    return JSONResponse(status_code=200 if is_ready else 503, content=body.model_dump())
