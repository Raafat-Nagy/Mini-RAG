.PHONY: database-help db-upgrade db-downgrade db-revision db-current db-history db-check

database-help: ## Show Database commands
	@printf "\n\033[1;32mDatabase Commands\033[0m\n"
	@awk 'BEGIN {FS = ":.*##"} /^db-[a-zA-Z_-]+:.*##/ {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\n"

db-upgrade: ## Apply database migrations
	uv run alembic upgrade head

db-downgrade: ## Roll back the latest migration
	uv run alembic downgrade -1

db-revision: ## Create a new migration (usage: make db-revision name="message")
	uv run alembic revision --autogenerate -m "$(name)"

db-current: ## Show current database revision
	uv run alembic current

db-history: ## Show migration history
	uv run alembic history

db-check: ## Check for missing model migrations
	uv run alembic check
