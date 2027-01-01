# Running the project

How to start every part on your own machine, and where to open it. Run all `make` commands from the
root of the repository; `make help` lists them.

## Quick start

After the [first-time setup](#first-time):

```bash
make compose-up-all             # every service: databases, embeddings server and Qdrant
make -j3 run worker front       # the API, the worker and the web app; Ctrl+C stops them
```

```bash
make compose-up-all && make -j3 run worker front
```

Then open [localhost:5173](http://localhost:5173).

To start only what you need, use `make database-up`, `make llama-up` and `make qdrant-up` in place of
`make compose-up-all`. Qdrant is needed only with `VECTOR_STORE_BACKEND=qdrant`.

## Links

| What               | Link                                                                         | Started by             |
| ------------------ | ---------------------------------------------------------------------------- | ---------------------- |
| **Web app**        | [localhost:5173](http://localhost:5173)                                      | `make front`           |
| **API docs**       | [localhost:8000/docs](http://localhost:8000/docs)                            | `make run`             |
| API health         | [localhost:8000/health/ready](http://localhost:8000/health/ready)            | `make run`             |
| Database (Adminer) | [localhost:8080](http://localhost:8080)                                      | `make database-up`     |
| Qdrant dashboard   | [localhost:6333/dashboard](http://localhost:6333/dashboard)                  | `make qdrant-up`       |
| Embeddings server  | [localhost:8001/health](http://localhost:8001/health)                        | `make llama-up`        |

These have no page to open; other parts connect to them:

| What              | Address          | Started by         |
| ----------------- | ---------------- | ------------------ |
| PostgreSQL        | `localhost:5432` | `make database-up` |
| Redis             | `localhost:6379` | `make database-up` |
| Background worker | no port          | `make worker`      |

## First time

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/), Docker, and Node.js 22.22 or later.

**1. Install the dependencies and create the `.env` files**

```bash
git clone https://github.com/Raafat-Nagy/Mini-RAG.git
cd Mini-RAG
make setup
make front-install
```

**2. Fill in the settings**

In `.env`, for Docker:

```bash
POSTGRES_PASSWORD=<a strong password>
```

In `backend/.env`, for the application:

```bash
# The same password as above
DATABASE_URL=postgresql+asyncpg://postgres:<the password>@127.0.0.1:5432/myapp
# Create it with: openssl rand -hex 32
JWT_SECRET_KEY=<a random secret>

# The chat model; this example uses Groq, with a key from https://console.groq.com/keys
CHAT_MODEL=openai/gpt-oss-120b
CHAT_MODEL_PROVIDER=groq
CHAT_MODEL_API_KEY=<your key>

# The local embeddings server
EMBEDDINGS_MODEL=all-MiniLM-L6-v2
EMBEDDINGS_PROVIDER=openai
EMBEDDINGS_BASE_URL=http://127.0.0.1:8001/v1
EMBEDDINGS_API_KEY=local
EMBEDDINGS_CHECK_CTX_LENGTH=false
```

Vectors are stored in PostgreSQL by default. To use Qdrant instead, add:

```bash
VECTOR_STORE_BACKEND=qdrant
QDRANT_URL=http://127.0.0.1:6333
```

**3. Start the services and create the tables**

```bash
make database-up    # PostgreSQL, Redis and Adminer
make llama-up       # embeddings server; downloads its 46 MB model on the first start
make qdrant-up      # only with VECTOR_STORE_BACKEND=qdrant
make db-upgrade     # create or update the tables
```

**4. Start the application** with `make -j3 run worker front`.

## Every day

Use the two commands of the [quick start](#quick-start). To read each log on its own, replace the
second one with three terminals:

| Terminal | Command       | What it does                      |
| -------- | ------------- | --------------------------------- |
| 1        | `make run`    | The API                           |
| 2        | `make worker` | Processes the files you upload    |
| 3        | `make front`  | The web app                       |

Open [localhost:5173](http://localhost:5173), create an account and a project, upload a PDF or TXT
file, press **Process**, and ask about it in **Chat** when the file is **Ready**.

After pulling new code, also run `make install`, `make front-install` and `make db-upgrade`.

## Stopping

Press `Ctrl+C` where the application runs, then:

```bash
make compose-down-all   # stops every service and keeps the data
```

`make compose-clean` also **deletes the database and the vectors**.

## Signing in to Adminer

| Field    | Value                                 |
| -------- | ------------------------------------- |
| System   | PostgreSQL                            |
| Server   | `db`                                  |
| Username | `POSTGRES_USER` from `.env`           |
| Password | `POSTGRES_PASSWORD` from `.env`       |
| Database | `POSTGRES_DB` from `.env`             |

## When something does not work

Open [localhost:8000/health/ready](http://localhost:8000/health/ready) first: it names the service
that is down. It does not check the worker.

| Problem                                   | What to do                                                                   |
| ----------------------------------------- | ---------------------------------------------------------------------------- |
| A file stays in processing                | Start `make worker`                                                          |
| The embeddings server is not reachable    | Run `make llama-up`; follow it with `make llama-logs`                        |
| The chat model has reached its usage limit | Wait, or check the limits of your key at the provider                        |
| The chat model is not responding          | Try again; if it stays, check `CHAT_MODEL_BASE_URL` and the provider's status page |
| The Qdrant server is not reachable        | Run `make qdrant-up`                                                         |
| Another device cannot open the API        | It listens on this machine only; `APP_HOST=0.0.0.0` opens it to the whole network |
| `Address already in use`                  | The program already runs in another terminal; `ss -ltnp` shows who has the port |
| `relation … does not exist`               | Run `make db-upgrade`                                                        |
| The database refuses the password         | Make it the same in `.env` and `backend/.env`. PostgreSQL keeps the password of its first start |
| A changed setting has no effect           | Restart `make run` and `make worker`                                         |
| Docker calls the embeddings server unhealthy | Trust the [health link](http://localhost:8001/health): the image checks another port |

More: [retrieval and chat](retrieval.md), [background jobs](jobs.md),
[logs and traces](observability.md), and the [API](api.md).
