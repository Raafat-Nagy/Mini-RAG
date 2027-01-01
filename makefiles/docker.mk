# Every service lives in docker-compose.yaml. Optional ones sit behind a
# profile: llama (local embeddings) and qdrant (alternative vector store).
# `--profile "*"` is what makes "everything" mean everything, including a
# service that was started explicitly earlier.
COMPOSE := docker compose
COMPOSE_ALL := docker compose --profile "*"

.PHONY: docker-help compose-up-all compose-down-all database-up database-down compose-build compose-restart compose-logs compose-ps compose-pull compose-clean llama-up llama-down llama-logs llama-ps qdrant-up qdrant-down qdrant-logs qdrant-ps

docker-help: ## Show Docker commands
	@printf "\n\033[1;32mDocker Commands\033[0m\n"
	@awk 'BEGIN {FS = ":.*##"} /^(database-up|database-down|(compose|llama|qdrant)-[a-zA-Z_-]+):.*##/ {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\n"

compose-up-all: ## Start every service: database, redis, adminer, llama and qdrant
	$(COMPOSE_ALL) up -d

compose-down-all: ## Stop every service without deleting volumes
	$(COMPOSE_ALL) down

database-up: ## Start only the database, redis and adminer
	$(COMPOSE) up -d db redis adminer

database-down: ## Stop only the database, redis and adminer
	$(COMPOSE) stop db redis adminer

compose-build: ## Build or rebuild every service
	$(COMPOSE_ALL) build

compose-restart: ## Restart every running service
	$(COMPOSE_ALL) restart

compose-logs: ## Follow logs from every service
	$(COMPOSE_ALL) logs -f

compose-ps: ## Show the status of every service
	$(COMPOSE_ALL) ps

compose-pull: ## Pull the image of every service
	$(COMPOSE_ALL) pull

compose-clean: ## Stop services and delete their volumes
	$(COMPOSE_ALL) down -v --remove-orphans

llama-up: ## Start the local embeddings backend
	$(COMPOSE) --profile llama up -d llama-embeddings

llama-down: ## Stop the local embeddings backend, keeping the database up
	$(COMPOSE) --profile llama stop llama-embeddings

llama-logs: ## Follow the local embeddings backend logs
	$(COMPOSE) --profile llama logs -f llama-embeddings

llama-ps: ## Show the local embeddings backend status
	$(COMPOSE) --profile llama ps llama-embeddings

qdrant-up: ## Start the optional qdrant backend
	$(COMPOSE) --profile qdrant up -d qdrant

qdrant-down: ## Stop the optional qdrant backend, keeping its volume
	$(COMPOSE) --profile qdrant stop qdrant

qdrant-logs: ## Follow the qdrant backend logs
	$(COMPOSE) --profile qdrant logs -f qdrant

qdrant-ps: ## Show the qdrant backend status
	$(COMPOSE) --profile qdrant ps qdrant
