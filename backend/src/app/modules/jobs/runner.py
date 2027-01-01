"""Run one step of a job in the worker: lock, attempts, retries and state.

The modules that own the work pass it in, so this file does not know what a step does.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import Any
from uuid import UUID

from celery import Task
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from app.config.settings import Settings, get_settings
from app.db.session import get_engine, session_scope
from app.exceptions.common import AppError, ErrorCode, TemporaryError
from app.exceptions.infrastructure import DatabaseNotConfiguredError
from app.modules.jobs.models import Job
from app.modules.jobs.repository import JobRepository
from app.modules.projects.public import ProjectAccess
from app.observability.logs import log_as
from app.queue.event_loop import run_async

logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 3
RETRY_BASE_SECONDS = 10
LOCK_RETRY_SECONDS = 30
UNEXPECTED_RETRY_SECONDS = 30


@dataclass(frozen=True, slots=True)
class JobWork:
    """What a step needs to run."""

    project_id: UUID
    owner_id: UUID
    options: dict[str, Any]


StepFunction = Callable[[AsyncSession, Settings, JobWork], Awaitable[dict[str, Any]]]


def run_job_step(task: Task, job_id: str, run: StepFunction) -> None:
    """Body of every job task; the task's name is the name of the step.

    Declare the task with max_retries=None: the jobs table counts the attempts.
    """

    async def run_step() -> int | None:
        # Inside the coroutine, because the event loop has a context of its own.
        with log_as(job_id):
            try:
                return await _run_step(UUID(job_id), task.name, run)
            except Exception:
                # The job state is unknown, for example because PostgreSQL is down.
                logger.exception(
                    "Job %s could not be tracked; it will be retried.", job_id
                )
                return UNEXPECTED_RETRY_SECONDS

    countdown = run_async(run_step())
    if countdown is not None:
        raise task.retry(countdown=countdown)


async def _run_step(job_id: UUID, step: str, run: StepFunction) -> int | None:
    """Return the seconds to wait before a retry, if the step needs one."""
    settings = get_settings()
    database_url = settings.database_url
    if not database_url:
        raise DatabaseNotConfiguredError()

    async with session_scope(database_url) as session:
        job = await JobRepository(session).get(job_id)
    if job is None:
        return None  # The project was deleted.

    async with project_lock(get_engine(database_url), job.project_id) as locked:
        if not locked:
            return LOCK_RETRY_SECONDS

        async with session_scope(database_url) as session:
            work = await _progress(session).start(job_id, step)
        if work is None:
            return None

        started = perf_counter()
        try:
            async with (
                asyncio.timeout(settings.job_timeout_seconds),
                session_scope(database_url) as session,
            ):
                result = await run(session, settings, work)
        except Exception as error:
            logger.exception("Job %s failed in step '%s'.", job_id, step)
            async with session_scope(database_url) as session:
                return await _progress(session).fail(job_id, error)

        async with session_scope(database_url) as session:
            await _progress(session).finish(job_id, step, result)
        logger.info(
            "Job %s finished step '%s' in %.1f s.",
            job_id,
            step,
            perf_counter() - started,
        )
    return None


@asynccontextmanager
async def project_lock(
    engine: AsyncEngine, project_id: UUID
) -> AsyncGenerator[bool, None]:
    """Yield whether this process now holds the project's advisory lock.

    The lock belongs to a dedicated connection, so PostgreSQL releases it by itself
    when the worker dies.
    """
    key = func.hashtextextended(str(project_id), 0)
    async with engine.connect() as connection:
        await connection.execution_options(isolation_level="AUTOCOMMIT")
        locked = bool(await connection.scalar(select(func.pg_try_advisory_lock(key))))
        try:
            yield locked
        finally:
            if locked:
                try:
                    await connection.execute(select(func.pg_advisory_unlock(key)))
                except (SQLAlchemyError, OSError):
                    # Closing the connection releases the lock as well.
                    await connection.invalidate()


def _progress(session: AsyncSession) -> "JobProgress":
    return JobProgress(JobRepository(session), ProjectAccess(session))


class JobProgress:
    """The state changes of a job while its steps run."""

    def __init__(self, jobs: JobRepository, projects: ProjectAccess) -> None:
        self._jobs = jobs
        self._projects = projects

    async def start(self, job_id: UUID, step: str) -> JobWork | None:
        """Claim an attempt, or return None when there is nothing to do.

        The queue can deliver a message twice, so a finished job or step is skipped.
        """
        job = await self._jobs.get(job_id, for_update=True)
        if job is None or job.finished_at is not None or job.step != step:
            return None
        if job.attempts >= MAX_ATTEMPTS:
            # The earlier attempts ended without an error, so they killed the worker.
            self._fail(job, ErrorCode.INTERNAL_ERROR, "The worker stopped repeatedly.")
            return None
        owner_id = await self._projects.get_owner_id(job.project_id)

        job.attempts += 1
        job.status = "running"
        job.updated_at = datetime.now(UTC)
        return JobWork(
            project_id=job.project_id,
            owner_id=owner_id,
            options=dict(job.params.get(step, {})),
        )

    async def finish(self, job_id: UUID, step: str, result: dict[str, Any]) -> None:
        job = await self._jobs.get(job_id, for_update=True)
        if job is None:
            return
        job.result = {**job.result, step: result}
        job.updated_at = datetime.now(UTC)

        if step == job.steps[-1]:
            job.status = "done"
            job.finished_at = datetime.now(UTC)
        else:
            job.status = "queued"
            job.step = job.steps[job.steps.index(step) + 1]
            job.attempts = 0

    async def fail(self, job_id: UUID, error: Exception) -> int | None:
        """Record a failed attempt and return the retry delay, if one is left."""
        job = await self._jobs.get(job_id, for_update=True)
        if job is None:
            return None
        if isinstance(error, AppError) and not isinstance(error, TemporaryError):
            # Expected failures, such as a missing model, do not fix themselves.
            self._fail(job, error.code, error.message)
            return None
        if job.attempts >= MAX_ATTEMPTS:
            message = (
                error.message
                if isinstance(error, TemporaryError)
                else f"The job failed after {MAX_ATTEMPTS} attempts."
            )
            self._fail(job, ErrorCode.INTERNAL_ERROR, message)
            return None

        job.status = "queued"
        job.updated_at = datetime.now(UTC)
        return RETRY_BASE_SECONDS * 2 ** (job.attempts - 1)

    @staticmethod
    def _fail(job: Job, code: ErrorCode, message: str) -> None:
        job.status = "failed"
        job.error_code = code.value
        job.error_message = message
        job.updated_at = job.finished_at = datetime.now(UTC)
