from typing import Annotated

from fastapi import Depends

from app.api.deps import DbSessionDep
from app.modules.jobs.repository import JobRepository
from app.modules.jobs.service import JobService
from app.modules.projects.public import ProjectAccess
from app.queue.celery_app import publish_job


def get_job_service(session: DbSessionDep) -> JobService:
    return JobService(
        jobs=JobRepository(session),
        projects=ProjectAccess(session),
        publish=publish_job,
    )


JobServiceDep = Annotated[JobService, Depends(get_job_service)]
