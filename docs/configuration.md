# Configuration

Each part has its own `.env`, documented in the `.env.example` beside it. Environment variables
win over the files.

| File            | Read by                                                       |
| --------------- | ------------------------------------------------------------- |
| `.env`          | Docker Compose: PostgreSQL, Qdrant and llama.cpp              |
| `backend/.env`  | The API, the worker and the migrations                        |
| `frontend/.env` | The web app's development server; optional, only for `API_URL` |

The backend settings that matter:

| Key                                                                                    | Purpose                                                                          |
| -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `DATABASE_URL`                                                                         | PostgreSQL connection used by the app and Alembic                                |
| `JWT_SECRET_KEY`, `JWT_ACCESS_TOKEN_EXPIRE_MINUTES`                                    | Token signing and lifetime                                                       |
| `EMBEDDINGS_MODEL`, `EMBEDDINGS_PROVIDER`, `EMBEDDINGS_BASE_URL`, `EMBEDDINGS_API_KEY` | Embedding provider; the app detects and caches the model's output size           |
| `CHAT_MODEL`, `CHAT_MODEL_PROVIDER`                                                    | Chat model used by `…/chat` and the debug endpoints                              |
| `VECTOR_STORE_BACKEND`                                                                 | `pgvector` (default) or `qdrant`                                                 |
| `SEARCH_MODE`, `HYBRID_DENSE_WEIGHT`, `HYBRID_CANDIDATES`                              | Retrieval defaults when a request omits `mode`                                   |
| `RERANKER_MODEL`                                                                       | Optional local reranker for chat; unset keeps the search order                   |
| `REDIS_URL`, `WORKER_CONCURRENCY`, `JOB_TIMEOUT_SECONDS`                               | Job broker, parallel jobs per worker, and the limit of one step                  |
| `JOB_RETENTION_DAYS`                                                                   | Days a finished job is kept before `make beat` deletes it                        |
| `CHUNK_SIZE`, `CHUNK_OVERLAP`                                                          | Default splitting settings (1000 / 150 characters)                               |

Models are created lazily, so the API starts without any AI configuration; the first request
that needs a model raises `503 ai_not_configured` if it is missing.
