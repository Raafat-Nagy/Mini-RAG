import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from celery.exceptions import Retry
from fastapi.testclient import TestClient
from httpx import Request, Response
from openai import AsyncOpenAI, InternalServerError

from app.ai.exceptions import AIModelNotConfiguredError
from app.config.settings import get_settings
from app.main import app
from app.modules.auth.deps import get_current_user
from app.modules.auth.public import UserData
from app.modules.documents.public import PROCESS_TASK
from app.modules.jobs import runner
from app.modules.jobs.deps import get_job_service
from app.modules.jobs.exceptions import (
    JobConflictError,
    JobNotFoundError,
    QueueUnavailableError,
)
from app.modules.jobs.models import Job
from app.modules.jobs.runner import MAX_ATTEMPTS, JobProgress, JobWork, run_job_step
from app.modules.jobs.service import RESEND_AFTER, JobService
from app.modules.projects.public import ProjectNotFoundError
from app.modules.rag.exceptions import ChunkTooLongError, EmbeddingsUnreachableError
from app.modules.rag.schemas.embedding import EMBED_TASK
from app.modules.rag.tasks import _build_embeddings
from app.observability.logs import current_id
from app.queue.celery_app import CLEANUP_TASK, celery_app, publish_job

PROJECT_ID, OWNER_ID = uuid4(), uuid4()
STEPS = ["first.task", "second.task"]
PARAMS = {"first.task": {"mode": "pending"}}


class FakeProjects:
    async def require_owner(
        self, project_id: UUID, owner_id: UUID, *, for_update: bool = False
    ) -> None:
        if owner_id != OWNER_ID:
            raise ProjectNotFoundError()

    async def get_owner_id(self, project_id: UUID) -> UUID:
        return OWNER_ID


class InMemoryJobs:
    """Keeps the repository contract, including one unfinished job per project."""

    def __init__(self) -> None:
        self.jobs: list[Job] = []
        self.commits = 0

    async def create_if_idle(self, *, project_id, kind, steps, params) -> Job | None:
        if await self.get_active(project_id) is not None:
            return None
        now = datetime.now(UTC)
        job = Job(
            id=uuid4(),
            project_id=project_id,
            kind=kind,
            steps=steps,
            step=steps[0],
            params=params,
            status="queued",
            attempts=0,
            result={},
            created_at=now,
            updated_at=now,
        )
        self.jobs.append(job)
        return job

    async def get_active(self, project_id: UUID) -> Job | None:
        return next(
            (
                job
                for job in self.jobs
                if job.project_id == project_id and job.status in {"queued", "running"}
            ),
            None,
        )

    async def get_latest(self, project_id: UUID) -> Job | None:
        jobs = [job for job in self.jobs if job.project_id == project_id]
        return max(jobs, key=lambda job: job.created_at, default=None)

    async def get(self, job_id: UUID, *, for_update: bool = False) -> Job | None:
        return next((job for job in self.jobs if job.id == job_id), None)

    async def commit(self) -> None:
        self.commits += 1


@pytest.fixture
def jobs() -> InMemoryJobs:
    return InMemoryJobs()


@pytest.fixture
def publish() -> Mock:
    return Mock()


@pytest.fixture
def service(jobs: InMemoryJobs, publish: Mock) -> JobService:
    return JobService(jobs=jobs, projects=FakeProjects(), publish=publish)


def submit(service: JobService, kind: str = "index", params: Any = PARAMS) -> Any:
    return asyncio.run(
        service.submit(PROJECT_ID, OWNER_ID, kind=kind, steps=STEPS, params=params)
    )


# Submitting


def test_a_job_is_committed_before_its_message_is_sent(
    service: JobService, jobs: InMemoryJobs, publish: Mock
) -> None:
    publish.side_effect = lambda *_: commits_when_sent.append(jobs.commits)
    commits_when_sent: list[int] = []

    job = submit(service)

    assert job.status == "queued"
    assert commits_when_sent == [1]
    publish.assert_called_once_with(job.id, STEPS)


def test_repeating_a_request_returns_the_same_job_without_sending_it_again(
    service: JobService, publish: Mock
) -> None:
    assert submit(service).id == submit(service).id
    publish.assert_called_once()


def test_repeating_a_request_resends_a_job_that_may_be_lost(
    service: JobService, jobs: InMemoryJobs, publish: Mock
) -> None:
    submit(service)
    jobs.jobs[0].updated_at -= RESEND_AFTER * 2

    submit(service)

    assert publish.call_count == 2
    assert datetime.now(UTC) - jobs.jobs[0].updated_at < timedelta(seconds=10)


@pytest.mark.parametrize(
    ("kind", "params"),
    [("process", PARAMS), ("index", {"first.task": {"mode": "all"}})],
)
def test_a_different_request_conflicts_with_the_unfinished_job(
    service: JobService, publish: Mock, kind: str, params: dict[str, Any]
) -> None:
    submit(service)
    with pytest.raises(JobConflictError):
        submit(service, kind, params)
    publish.assert_called_once()


def test_a_job_that_ends_during_a_request_does_not_cause_a_conflict(
    service: JobService, jobs: InMemoryJobs, publish: Mock
) -> None:
    first = submit(service)
    get_active = jobs.get_active

    async def finish_then_look(project_id: UUID) -> Job | None:
        jobs.jobs[0].status = "done"
        jobs.get_active = get_active
        return await get_active(project_id)

    create_if_idle = jobs.create_if_idle

    async def busy_once(**values: Any) -> Job | None:
        jobs.create_if_idle = create_if_idle
        jobs.get_active = finish_then_look
        return None

    jobs.create_if_idle = busy_once

    second = submit(service, "process")

    assert second.id != first.id
    assert second.status == "queued"
    assert publish.call_count == 2


def test_an_unreachable_queue_does_not_block_the_project(
    service: JobService, jobs: InMemoryJobs, publish: Mock
) -> None:
    publish.side_effect = ConnectionError("redis is down")
    with pytest.raises(QueueUnavailableError):
        submit(service)
    assert jobs.jobs[0].status == "failed"
    assert jobs.jobs[0].error_code == "queue_unavailable"

    publish.side_effect = None
    assert submit(service).status == "queued"


def test_jobs_are_hidden_from_other_users(service: JobService) -> None:
    job = submit(service)
    assert asyncio.run(service.get(job.id, OWNER_ID)).id == job.id
    with pytest.raises(JobNotFoundError):
        asyncio.run(service.get(job.id, uuid4()))


# Progress


def test_an_index_job_moves_through_its_steps(
    service: JobService, jobs: InMemoryJobs
) -> None:
    job_id = submit(service).id
    progress, job = JobProgress(jobs, FakeProjects()), jobs.jobs[0]

    async def run() -> None:
        work = await progress.start(job_id, "first.task")
        assert work is not None
        assert (work.project_id, work.owner_id) == (PROJECT_ID, OWNER_ID)
        assert work.options == {"mode": "pending"}
        assert (job.status, job.attempts) == ("running", 1)
        await progress.finish(job_id, "first.task", {"processed_count": 2})
        assert (job.status, job.step, job.attempts) == ("queued", "second.task", 0)

        # A duplicate of the first message must not run the step again.
        assert await progress.start(job_id, "first.task") is None

        assert await progress.start(job_id, "second.task") is not None
        await progress.finish(job_id, "second.task", {"chunks": 4})
        assert await progress.start(job_id, "second.task") is None

    asyncio.run(run())
    assert job.status == "done"
    assert job.finished_at is not None
    assert job.result == {
        "first.task": {"processed_count": 2},
        "second.task": {"chunks": 4},
    }


def test_temporary_errors_are_retried_with_growing_delays_then_fail(
    service: JobService, jobs: InMemoryJobs
) -> None:
    job_id = submit(service).id
    progress = JobProgress(jobs, FakeProjects())

    async def run() -> list[int | None]:
        delays = []
        for _ in range(MAX_ATTEMPTS):
            assert await progress.start(job_id, "first.task") is not None
            delays.append(await progress.fail(job_id, ConnectionError("secret host")))
        # The chain still delivers the next step; it must not run.
        assert await progress.start(job_id, "second.task") is None
        return delays

    assert asyncio.run(run()) == [10, 20, None]
    assert jobs.jobs[0].status == "failed"
    assert "secret host" not in (jobs.jobs[0].error_message or "")


def test_a_known_temporary_error_is_retried_and_its_message_is_kept(
    service: JobService, jobs: InMemoryJobs
) -> None:
    job_id = submit(service).id
    progress = JobProgress(jobs, FakeProjects())

    async def run() -> list[int | None]:
        delays = []
        for _ in range(MAX_ATTEMPTS):
            await progress.start(job_id, "first.task")
            delays.append(await progress.fail(job_id, EmbeddingsUnreachableError()))
        return delays

    assert asyncio.run(run()) == [10, 20, None]
    assert jobs.jobs[0].error_message == EmbeddingsUnreachableError.default_message


def test_expected_errors_fail_without_a_retry(
    service: JobService, jobs: InMemoryJobs
) -> None:
    job_id = submit(service).id
    progress = JobProgress(jobs, FakeProjects())

    async def run() -> int | None:
        await progress.start(job_id, "first.task")
        return await progress.fail(job_id, AIModelNotConfiguredError("No model."))

    assert asyncio.run(run()) is None
    assert jobs.jobs[0].error_code == "ai_not_configured"
    assert jobs.jobs[0].error_message == "No model."


def test_a_job_that_keeps_killing_the_worker_is_stopped(
    service: JobService, jobs: InMemoryJobs
) -> None:
    job_id = submit(service).id
    progress = JobProgress(jobs, FakeProjects())

    async def run() -> None:
        for _ in range(MAX_ATTEMPTS):
            assert await progress.start(job_id, "first.task") is not None
        assert await progress.start(job_id, "first.task") is None

    asyncio.run(run())
    assert jobs.jobs[0].status == "failed"


# Celery


def test_a_stopped_embeddings_server_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    async def get_store(settings: Any) -> None:
        client = AsyncOpenAI(
            base_url="http://127.0.0.1:1/v1", api_key="x", max_retries=0
        )
        await client.embeddings.create(model="m", input="text")

    monkeypatch.setattr("app.modules.rag.tasks._get_vector_store", get_store)
    work = JobWork(project_id=PROJECT_ID, owner_id=OWNER_ID, options={})

    with pytest.raises(EmbeddingsUnreachableError):
        asyncio.run(_build_embeddings(Mock(), get_settings(), work))


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("input (900 tokens) is too large to process", ChunkTooLongError),
        ("something else", InternalServerError),
    ],
)
def test_chunks_that_the_model_cannot_read_are_explained(
    monkeypatch: pytest.MonkeyPatch, message: str, expected: type[Exception]
) -> None:
    response = Response(500, request=Request("POST", "http://embeddings"))
    refusal = InternalServerError(message, response=response, body=None)
    monkeypatch.setattr(
        "app.modules.rag.tasks._get_vector_store", AsyncMock(side_effect=refusal)
    )
    work = JobWork(project_id=PROJECT_ID, owner_id=OWNER_ID, options={})

    with pytest.raises(expected):
        asyncio.run(_build_embeddings(Mock(), get_settings(), work))


def test_the_worker_registers_the_tasks_that_the_endpoints_send() -> None:
    celery_app.loader.import_default_modules()
    assert {PROCESS_TASK, EMBED_TASK, CLEANUP_TASK} <= set(celery_app.tasks)
    # The jobs table decides when to stop, so Celery must not.
    assert celery_app.tasks[PROCESS_TASK].max_retries is None
    assert celery_app.tasks[EMBED_TASK].max_retries is None


def test_beat_sends_the_cleanup_of_old_jobs_once_a_day() -> None:
    (entry,) = celery_app.conf.beat_schedule.values()
    assert entry["task"] == CLEANUP_TASK
    now = datetime(2026, 1, 1, tzinfo=UTC)
    assert entry["schedule"].remaining_estimate(now) <= timedelta(days=1)


def test_the_worker_settings_keep_jobs_when_a_worker_dies() -> None:
    conf = celery_app.conf
    assert conf.task_acks_late is True
    assert conf.task_reject_on_worker_lost is True
    assert conf.worker_prefetch_multiplier == 1
    visibility = conf.broker_transport_options["visibility_timeout"]
    assert visibility > get_settings().job_timeout_seconds


def test_steps_are_sent_as_a_chain_that_carries_only_the_job_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    send = Mock()
    monkeypatch.setattr("celery.app.task.Task.apply_async", send)
    monkeypatch.setattr("celery.app.base.Celery.send_task", send)
    job_id = uuid4()

    publish_job(job_id, STEPS)

    send.assert_called_once()
    assert str(job_id) in str(send.call_args)
    following = send.call_args.kwargs["chain"]
    assert [step["task"] for step in following] == ["second.task"]
    assert json.loads(json.dumps(following[0]["args"])) == [str(job_id)]
    assert following[0]["immutable"] is True


def test_tasks_share_one_event_loop_and_retry_when_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loops, ids, outcomes = [], [], [None, 30, RuntimeError("database is down")]

    async def run_step(job_id: UUID, step: str, run: Any) -> int | None:
        loops.append(asyncio.get_running_loop())
        # Every log line of the step carries the id of its job.
        ids.append(current_id() == str(job_id))
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(runner, "_run_step", run_step)
    retry = Mock(return_value=Retry())
    task = Mock(retry=retry)

    run_job_step(task, str(uuid4()), AsyncMock())
    retry.assert_not_called()
    for _ in range(2):
        with pytest.raises(Retry):
            run_job_step(task, str(uuid4()), AsyncMock())

    assert [call.kwargs["countdown"] for call in retry.call_args_list] == [30, 30]
    assert len({id(loop) for loop in loops}) == 1
    assert ids == [True, True, True]


def test_the_latest_job_is_found_again_by_its_project_owner_only(
    service: JobService, jobs: InMemoryJobs
) -> None:
    assert asyncio.run(service.get_latest(PROJECT_ID, OWNER_ID)) is None
    submit(service)
    jobs.jobs[0].status = "done"
    second = submit(service, "embed")

    latest = asyncio.run(service.get_latest(PROJECT_ID, OWNER_ID))

    assert latest is not None and latest.id == second.id
    with pytest.raises(ProjectNotFoundError):
        asyncio.run(service.get_latest(PROJECT_ID, uuid4()))


# HTTP


def test_endpoints_queue_jobs_and_report_them(
    service: JobService, publish: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = UserData(id=OWNER_ID, email="a@example.com", created_at=datetime.now(UTC))
    overrides = {
        get_current_user: lambda: user,
        get_job_service: lambda: service,
    }
    for dependency, override in overrides.items():
        monkeypatch.setitem(app.dependency_overrides, dependency, override)

    with TestClient(app) as client:
        none = client.get(f"/api/v1/projects/{PROJECT_ID}/jobs/latest")
        queued = client.post(f"/api/v1/projects/{PROJECT_ID}/index")
        latest = client.get(f"/api/v1/projects/{PROJECT_ID}/jobs/latest")
        conflict = client.post(f"/api/v1/projects/{PROJECT_ID}/embeddings")
        state = client.get(f"/api/v1/jobs/{queued.json()['data']['id']}")
        missing = client.get(f"/api/v1/jobs/{uuid4()}")
        publish.side_effect = ConnectionError
        unavailable = client.post(f"/api/v1/projects/{uuid4()}/embeddings")

    assert none.status_code == 200 and none.json()["data"] is None
    assert latest.json()["data"] == queued.json()["data"]
    assert queued.status_code == 202
    assert queued.json()["data"]["steps"] == [PROCESS_TASK, EMBED_TASK]
    assert conflict.status_code == 409
    assert state.json()["data"]["status"] == "queued"
    assert missing.status_code == 404
    assert unavailable.status_code == 503
    assert unavailable.json()["error"]["code"] == "queue_unavailable"
