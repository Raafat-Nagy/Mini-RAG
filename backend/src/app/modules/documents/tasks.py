"""Background work of the documents module."""

from typing import Any
from uuid import UUID

from celery import Task, shared_task
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import Settings
from app.modules.documents.deps import get_document_processing_service
from app.modules.documents.schemas.processing import PROCESS_TASK
from app.modules.jobs.public import JobWork, run_job_step


@shared_task(bind=True, name=PROCESS_TASK, max_retries=None)
def process_documents(self: Task, job_id: str) -> None:
    run_job_step(self, job_id, _process_documents)


async def _process_documents(
    session: AsyncSession, settings: Settings, work: JobWork
) -> dict[str, Any]:
    service = get_document_processing_service(session, settings)
    options = dict(work.options)
    document_id = options.pop("document_id", None)
    if document_id is not None:
        document = await service.process(UUID(document_id), work.owner_id, **options)
        return document.model_dump(mode="json")

    document_ids = options.pop("document_ids", None)
    result = await service.process_project(
        work.project_id,
        work.owner_id,
        **options,
        document_ids=document_ids and [UUID(value) for value in document_ids],
        # Keep finished documents if a later one stops the worker.
        after_document=session.commit,
    )
    return result.model_dump(mode="json")
