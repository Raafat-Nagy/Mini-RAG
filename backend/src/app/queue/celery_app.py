"""Celery configuration, shared by the API (sends jobs) and the worker (runs them)."""

from collections.abc import Sequence
from logging.config import dictConfig
from typing import Any
from uuid import UUID

from celery import Celery, chain
from celery.schedules import crontab
from celery.signals import setup_logging

from app.config.settings import get_settings
from app.observability.logs import LOG_CONFIG

# Modules own their tasks; a new task module is only registered here.
TASK_MODULES = [
    "app.modules.documents.tasks",
    "app.modules.jobs.tasks",
    "app.modules.rag.tasks",
]
# Deletes old finished jobs; Celery beat sends it once a day.
CLEANUP_TASK = "jobs.cleanup"

settings = get_settings()

celery_app = Celery("mini-rag", broker=settings.redis_url, include=TASK_MODULES)
celery_app.conf.update(
    task_default_queue="mini-rag",
    # The jobs table keeps the state and the results.
    task_ignore_result=True,
    # Acknowledge after the work, so a job survives a worker that dies. This is safe
    # because every step can run twice.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    worker_concurrency=settings.worker_concurrency,
    broker_connection_retry_on_startup=True,
    broker_transport_options={
        # Redis redelivers an unacknowledged message after this long, so it must
        # exceed the longest step.
        "visibility_timeout": settings.job_timeout_seconds * 2,
        "socket_connect_timeout": 3,
    },
    # Only `make beat` reads this. Times are UTC.
    beat_schedule={
        "delete-old-jobs": {"task": CLEANUP_TASK, "schedule": crontab(hour=3, minute=0)}
    },
    # Requests wait for the publish, so fail quickly when Redis is down.
    task_publish_retry_policy={
        "max_retries": 1,
        "interval_start": 0,
        "interval_step": 0.2,
        "interval_max": 0.2,
    },
)


@setup_logging.connect
def configure_logging(**_: Any) -> None:
    """Connecting to this signal also stops Celery from adding its own format."""
    dictConfig(LOG_CONFIG)


def publish_job(job_id: UUID, steps: Sequence[str]) -> None:
    """Send the named tasks as a chain: each starts after the previous one returns.

    Only the job id travels through Redis, so the signatures are immutable and
    ignore the previous task's return value.
    """
    chain(
        *(
            celery_app.signature(step, args=(str(job_id),), immutable=True)
            for step in steps
        )
    ).apply_async()
