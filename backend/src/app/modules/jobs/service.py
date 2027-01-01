"""Accept background jobs and report their state to the project owner."""

import asyncio
import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from app.modules.jobs.exceptions import (
    JobConflictError,
    JobNotFoundError,
    QueueUnavailableError,
)
from app.modules.jobs.models import Job
from app.modules.jobs.repository import JobRepository
from app.modules.jobs.schemas import JobData
from app.modules.projects.public import ProjectAccess, ProjectNotFoundError

logger = logging.getLogger(__name__)
# Repeating a request sends the job again after this long, in case its message was
# lost. A duplicate message is harmless: the project lock and the status stop it.
RESEND_AFTER = timedelta(minutes=1)

PublishJob = Callable[[UUID, Sequence[str]], None]


class JobService:
    def __init__(
        self, *, jobs: JobRepository, projects: ProjectAccess, publish: PublishJob
    ) -> None:
        self._jobs = jobs
        self._projects = projects
        self._publish = publish

    async def submit(
        self,
        project_id: UUID,
        owner_id: UUID,
        *,
        kind: str,
        steps: list[str],
        params: dict[str, Any],
    ) -> JobData:
        """Queue a job, or return the project's unfinished job if it is the same.

        `steps` are Celery task names in order; `params` holds their options.
        """
        await self._projects.require_owner(project_id, owner_id, for_update=True)
        job, created = None, False
        # Twice, because the unfinished job can end between the two statements.
        for _ in range(2):
            job = await self._jobs.create_if_idle(
                project_id=project_id, kind=kind, steps=steps, params=params
            )
            created = job is not None
            job = job or await self._jobs.get_active(project_id)
            if job is not None:
                break
        if job is None or job.kind != kind or job.params != params:
            raise JobConflictError()
        if not created:
            if datetime.now(UTC) - job.updated_at < RESEND_AFTER:
                return JobData.model_validate(job)
            job.updated_at = datetime.now(UTC)

        # Commit first: a worker may receive the message immediately.
        await self._jobs.commit()
        await self._send(job, created=created)
        return JobData.model_validate(job)

    async def get(self, job_id: UUID, owner_id: UUID) -> JobData:
        job = await self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError()
        try:
            await self._projects.require_owner(job.project_id, owner_id)
        except ProjectNotFoundError as exc:
            raise JobNotFoundError() from exc
        return JobData.model_validate(job)

    async def get_latest(self, project_id: UUID, owner_id: UUID) -> JobData | None:
        await self._projects.require_owner(project_id, owner_id)
        job = await self._jobs.get_latest(project_id)
        return None if job is None else JobData.model_validate(job)

    async def _send(self, job: Job, *, created: bool) -> None:
        try:
            await asyncio.to_thread(self._publish, job.id, job.steps)
        except Exception as exc:
            logger.exception("Job %s could not be sent to the queue.", job.id)
            if created:
                # Do not leave a job that blocks the project and never runs.
                error = QueueUnavailableError()
                job.status = "failed"
                job.error_code = error.code.value
                job.error_message = error.message
                job.finished_at = datetime.now(UTC)
                await self._jobs.commit()
            raise QueueUnavailableError() from exc
        # Links the id of this request to the lines of the job in the worker.
        logger.info("Job %s (%s) was sent to the queue.", job.id, job.kind)
