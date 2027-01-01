# Python commands run inside backend/.
UV_RUN := uv run --directory backend

include makefiles/docker.mk
include makefiles/database.mk
include makefiles/frontend.mk

.DEFAULT_GOAL := help
.PHONY: help setup install run worker beat eval test lint format typecheck check

help: ## Show all available commands
	@printf "\n\033[1;32mProject Commands\033[0m\n"
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z_-]+:.*##/ {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\n"

setup: ## Create the .env files and sync dependencies
	@test -f .env || cp .env.example .env
	@test -f backend/.env || cp backend/.env.example backend/.env
	uv sync --directory backend --extra dev --extra qdrant

install: ## Install project dependencies
	uv sync --directory backend --extra dev --extra qdrant

run: ## Run the FastAPI development server
	$(UV_RUN) python -m app

worker: ## Run the background worker
	$(UV_RUN) celery -A app.queue.celery_app:celery_app worker --loglevel=info

beat: ## Run the scheduler that deletes old jobs once a day
	$(UV_RUN) celery -A app.queue.celery_app:celery_app beat --loglevel=info

eval: ## Measure retrieval quality; needs the API, the worker and their services
	$(UV_RUN) python evaluation/run.py --details

test: ## Run the test suite
	$(UV_RUN) pytest -q

lint: ## Lint the code with ruff
	$(UV_RUN) ruff check src tests alembic evaluation

format: ## Format the code with ruff
	$(UV_RUN) ruff format src tests alembic evaluation

typecheck: ## Type-check the application with mypy
	$(UV_RUN) mypy

check: lint typecheck test ## Run lint, type-check, and tests
