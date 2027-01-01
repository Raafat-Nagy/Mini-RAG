"""Housekeeping of the jobs table, started by Celery beat."""

import logging
from datetime import UTC, datetime, timedelta

from celery import shared_task

from app.config.settings import get_settings
from app.db.session import session_scope
from app.modules.jobs.repository import JobRepository
from app.queue.celery_app import CLEANUP_TASK
from app.queue.event_loop import run_async

logger = logging.getLogger(__name__)


@shared_task(name=CLEANUP_TASK)
def delete_old_jobs() -> None:
    deleted = run_async(_delete_old_jobs())
    logger.info("Deleted %s old jobs.", deleted)


async def _delete_old_jobs() -> int:
    """Unfinished jobs are kept, however old they are."""
    settings = get_settings()
    cutoff = datetime.now(UTC) - timedelta(days=settings.job_retention_days)
    async with session_scope(settings.database_url) as session:
        return await JobRepository(session).delete_finished_before(cutoff)
