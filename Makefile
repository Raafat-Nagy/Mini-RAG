include makefiles/docker.mk
include makefiles/database.mk

.DEFAULT_GOAL := help
.PHONY: help setup install run test lint format typecheck check

help: ## Show all available commands
	@printf "\n\033[1;32mProject Commands\033[0m\n"
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z_-]+:.*##/ {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\n"

setup: ## Create .env and sync dependencies
	@test -f .env || cp .env.example .env
	uv sync --extra dev

install: ## Install project dependencies
	uv sync --extra dev

run: ## Run the FastAPI development server
	uv run python -m app

test: ## Run the test suite
	uv run pytest -q

lint: ## Lint the code with ruff
	uv run ruff check src tests alembic

format: ## Format the code with ruff
	uv run ruff format src tests alembic

typecheck: ## Type-check the application with mypy
	uv run mypy

check: lint typecheck test ## Run lint, type-check, and tests
