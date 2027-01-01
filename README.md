<div align="center">

# Mini-RAG

### Ask questions about your own PDF and TXT files, and read the text behind every answer

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C?logo=langgraph&logoColor=white)](https://www.langchain.com/langgraph)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)

[Demo video](#demo-video) · [Features](#features) · [How it works](#how-it-works) · [Tech stack](#tech-stack) · [Project structure](#project-structure) · [Getting started](#getting-started) · [Documentation](#documentation)

</div>

## Overview

**Mini-RAG** is an end-to-end Retrieval-Augmented Generation (RAG) application. You create a project,
upload its files, and ask about them in plain language. The app finds the passages that match your
question, answers only from them, and shows which file each answer came from, so you can check it
yourself.

It is a full system, not only a pipeline: a **React** web app with accounts and saved conversations, a
**FastAPI** backend, **LangGraph** to plan and check each answer, **PostgreSQL with pgvector** or
**Qdrant** for search, and **Celery** workers that process files in the background. The embeddings run
on your own machine with **llama.cpp**.

## Demo video

Watch the full demonstration on YouTube:

[![Watch the Mini-RAG demo](https://img.youtube.com/vi/fyUa7K31rB0/maxresdefault.jpg)](https://youtu.be/fyUa7K31rB0)

## Features

- **Answers with sources.** Every answer shows the files it came from; open one to read the exact text.
- **No guessing.** When the files do not hold the answer, it says so.
- **Follow-up questions.** Conversations are saved per project, and answers appear as they are written.
- **Two ways to search.** By meaning, or by meaning and words together, with an optional reranker.
- **Work in the background.** Files are split and embedded by a worker while the app stays usable.
- **Private projects.** Each account sees only its own projects, files and conversations.

## How it works

```mermaid
%%{init: {"theme": "neutral"}}%%
flowchart LR
    subgraph Files
        A[PDF or TXT] --> B[Split into chunks] --> C[Embed with llama.cpp]
    end
    C --> D[(pgvector or Qdrant)]
    subgraph Chat
        E[Question] --> F[Plan the search] --> G[Retrieve] --> H[Rerank, optional] --> I[Answer with sources]
    end
    D --> G
```

If the retrieved text is not enough to answer, the chat searches once more before it replies.

## Tech stack

<p align="center">
  <img src="docs/images/banner.png" alt="The layers of Mini-RAG: web app, API, answers, search and services" width="720">
</p>

| Part       | Technology                                                       |
| ---------- | ---------------------------------------------------------------- |
| Web app    | React 19, TypeScript, TanStack Query, Tailwind CSS 4, Vite       |
| API        | FastAPI, Pydantic 2, SQLAlchemy 2, Alembic, JWT                  |
| Answers    | LangGraph, LangChain, Groq or another chat model provider        |
| Search     | PostgreSQL 18 with pgvector, or Qdrant; llama.cpp for embeddings |
| Background | Celery, Redis                                                    |
| Tracing    | LangSmith, optional                                              |
| Tooling    | Docker Compose, uv, ruff, mypy, pytest, GitHub Actions           |

## Project structure

```text
Mini-RAG/
├── backend/
│   ├── src/app/
│   │   ├── modules/       auth, projects, documents, jobs, conversations, rag
│   │   ├── ai/            chat and embeddings models
│   │   ├── queue/         Celery worker
│   │   └── ...            API, settings, database, logs and traces
│   ├── alembic/           database migrations
│   ├── evaluation/        measures retrieval quality
│   └── tests/
├── frontend/src/
│   ├── pages/             sign in, projects, files, chat
│   ├── components/        shared interface parts
│   └── api/               typed API client and hooks
├── docs/                  guides
├── docker-compose.yaml    PostgreSQL, Redis, Qdrant, llama.cpp
└── Makefile               every command
```

## Getting started

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/), Docker, Node.js 22.22 or later, and
a key for a chat model, such as one from [Groq](https://console.groq.com/keys).

```bash
git clone https://github.com/Raafat-Nagy/Mini-RAG.git
cd Mini-RAG
make setup            # dependencies, and the .env files from their examples
make front-install
```

Fill in `.env` and `backend/.env`;
[the running guide](docs/running.md#first-time) shows which values to set. Then:

```bash
make database-up      # PostgreSQL, Redis and Adminer
make llama-up         # embeddings server; downloads a 46 MB model the first time
make db-upgrade       # create the tables
make -j3 run worker front
```

Open [localhost:5173](http://localhost:5173), create an account and a project, upload a file, press
**Process**, and ask about it in **Chat**.

## Documentation

| Page                                     | What it covers                                         |
| ---------------------------------------- | ------------------------------------------------------ |
| [Running](docs/running.md)               | Setup, ports, daily commands, and fixing problems      |
| [Configuration](docs/configuration.md)   | The settings of each part                              |
| [API](docs/api.md)                       | Routes, with an example using `curl`                   |
| [Architecture](docs/architecture.md)     | Modules, their boundaries, folders, and limitations    |
| [Retrieval and chat](docs/retrieval.md)  | Search modes, the chat workflow, and measuring quality |
| [Background jobs](docs/jobs.md)          | The worker, failures, and retries                      |
| [Logs and traces](docs/observability.md) | Following a request, a job, or an answer               |
| [Development](docs/development.md)       | Commands, tests, and common issues                     |

---

<div align="center">

[![Portfolio](https://img.shields.io/badge/Portfolio-Raafat--Nagy.github.io-1d5c4b)](https://raafat-nagy.github.io)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Profile-0A66C2)](https://www.linkedin.com/in/raafat-nagy/)
[![GitHub](https://img.shields.io/badge/GitHub-Profile-181717?logo=github&logoColor=white)](https://github.com/Raafat-Nagy)

</div>
