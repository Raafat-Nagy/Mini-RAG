from uuid import UUID

from fastapi import APIRouter

from app.api.responses import ApiResponse
from app.modules.auth.deps import CurrentUserDep
from app.modules.jobs.deps import JobServiceDep
from app.modules.jobs.schemas import JobData

project_router = APIRouter()
router = APIRouter()


@project_router.get(
    "/{project_id}/jobs/latest",
    response_model=ApiResponse[JobData],
    summary="Get the latest background job of a project",
    description=(
        "Returns the most recent job, finished or not. The data is null when the "
        "project has none, or when its old jobs were cleaned up."
    ),
)
async def get_latest_job(
    project_id: UUID, user: CurrentUserDep, jobs: JobServiceDep
) -> ApiResponse[JobData]:
    job = await jobs.get_latest(project_id, user.id)
    message = "The project has no jobs." if job is None else f"The job is {job.status}."
    return ApiResponse(success=True, message=message, data=job)


@router.get(
    "/{job_id}",
    response_model=ApiResponse[JobData],
    summary="Get the state of a background job",
    description="Returns the job only to the owner of its project.",
)
async def get_job(
    job_id: UUID, user: CurrentUserDep, jobs: JobServiceDep
) -> ApiResponse[JobData]:
    job = await jobs.get(job_id, user.id)
    return ApiResponse(success=True, message=f"The job is {job.status}.", data=job)
