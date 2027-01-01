# Background jobs

Processing documents and building vectors can take minutes, so they run in a Celery worker. The
API answers `202` with a job, and the client polls `GET /api/v1/jobs/{id}`. After a page reload,
`GET /api/v1/projects/{id}/jobs/latest` finds the job again.

| Endpoint                                       | Kind               | Steps                             |
| ---------------------------------------------- | ------------------ | --------------------------------- |
| `POST /api/v1/projects/{id}/documents/process` | `process`          | `documents.process`               |
| `POST /api/v1/documents/{id}/process`          | `process_document` | `documents.process`               |
| `POST /api/v1/projects/{id}/embeddings`        | `embed`            | `rag.embed`                       |
| `POST /api/v1/projects/{id}/index`             | `index`            | `documents.process` → `rag.embed` |

`index` is a Celery chain: `rag.embed` starts after `documents.process` returns. A file that cannot be processed
is reported in the result and does not stop the others. `document_ids` in the body of `index` or
`process` limits the job to some files.

## Where the code lives

| Question                                   | Place                    |
| ------------------------------------------ | ------------------------ |
| How is a message delivered?                | `app/queue/`             |
| What state is the job in? Should it retry? | `modules/jobs/`          |
| What runs in the background?               | `tasks.py` of its module |
| How is the work done?                      | `services/` of its module |

To add a job, write a task in its module that calls `run_job_step`, list the task module in
`app/queue/celery_app.py`, and queue it with `JobService.submit`.

## Who keeps what

- **Redis** is the broker. It carries messages that contain only a job id.
- **PostgreSQL** keeps the state, result and error in the `jobs` table. Celery's own result
  backend is not used.

The job row is committed before its message is sent, so a worker always finds it.

## Running a job twice is safe

Redis can deliver a message more than once. Three layers handle that:

1. A partial unique index allows one unfinished job per project. Repeating a request returns the
   same job; a different request gets `409`.
2. The worker holds a PostgreSQL advisory lock on the project while it runs a step. If the lock is
   taken, the task tries again after 30 seconds. PostgreSQL releases the lock when a worker dies.
3. The steps are idempotent: finished steps, unchanged files and stored vectors are skipped, and
   each document is committed on its own.

## Failures

| What happens                                 | Result                                                      |
| -------------------------------------------- | ----------------------------------------------------------- |
| Temporary error, such as a model that is down | Retried after 10 and 20 seconds, then `failed` with the reason |
| Expected error, such as a missing model       | `failed` at once, with its code and message                 |
| A worker process dies                        | The message returns to the queue (`task_acks_late`)         |
| The whole worker machine dies                | Redis redelivers, at least twice `JOB_TIMEOUT_SECONDS` later |
| A job keeps killing its worker               | `failed` after 3 attempts                                   |
| Redis is down when a job is requested        | `503 queue_unavailable`, and the job is marked `failed`     |

A step that runs longer than `JOB_TIMEOUT_SECONDS` is retried. Mode `pending` continues from what
is already stored; mode `all` starts again, so raise the limit before rebuilding a large project.

To resume a job sooner, or if its message was lost, repeat the same request: after one minute
without a state change it sends the message again.

## Old jobs

Finished jobs stay in the table so their result can be read later. `make beat` runs Celery beat,
which sends `jobs.cleanup` every day at 03:00 UTC; a worker then deletes the `done` and `failed`
jobs that ended more than `JOB_RETENTION_DAYS` (default 30) ago. Unfinished jobs are never
deleted. Beat is optional, and only one instance of it should run.

## Running the worker

```bash
make database-up
make db-upgrade
make worker
```

The worker needs the same `backend/.env` and the same `UPLOAD_DIR` as the API. Restart it after changing
the code or the settings. `WORKER_CONCURRENCY` (default 2) is the number of jobs it runs at once.
