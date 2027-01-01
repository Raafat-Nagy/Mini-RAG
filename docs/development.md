# Development

| Command                                     | What it runs                          |
| ------------------------------------------- | ------------------------------------- |
| `make run`                                  | Uvicorn with reload when `DEBUG=true` |
| `make worker`                               | Celery worker for background jobs     |
| `make beat`                                 | Daily cleanup of old jobs (optional)  |
| `make eval`                                 | Retrieval quality on `backend/evaluation/`    |
| `make front` / `make front-build`           | Web app with reload / checked build   |
| `make test`                                 | `pytest -q` in `backend/`                    |
| `make lint` / `make format`                 | ruff check / ruff format              |
| `make typecheck`                            | mypy                                  |
| `make check`                                | lint + typecheck + tests              |
| `make db-revision name="..."`               | Autogenerate a migration              |
| `make compose-up-all` / `make compose-down-all` | All services / stop everything        |

Tests are synchronous (`pytest` without `pytest-asyncio`), so coroutines are wrapped with
`asyncio.run(...)`. `make compose-clean` removes containers **and volumes**, including the
database.

## Common issues

| Symptom                                         | Fix                                                            |
| ----------------------------------------------- | -------------------------------------------------------------- |
| `503 ai_not_configured`                         | Set `CHAT_MODEL` / `EMBEDDINGS_MODEL` in `backend/.env`              |
| `Prompt contains invalid tokens` from llama.cpp | Keep `EMBEDDINGS_CHECK_CTX_LENGTH=false`                       |
| Search returns nothing                          | Run `POST …/embeddings` after processing; check the project id |
| A job stays `queued`                            | Start `make worker`                                            |
| Not sure which service is down                  | `curl localhost:8000/health/ready` names it                    |
| `503 queue_unavailable`                         | Start Redis with `make database-up`                            |
| `ModuleNotFoundError: qdrant_client`            | `make install`                                                 |
