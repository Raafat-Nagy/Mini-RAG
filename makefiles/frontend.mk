.PHONY: front front-install front-build front-types

front: ## Run the web app on http://localhost:5173; needs `make run`
	cd frontend && npm run dev

front-install: ## Install the web app dependencies
	cd frontend && npm ci

front-build: ## Type-check and build the web app
	cd frontend && npm run build

front-types: ## Regenerate the web app's API types after an API change
	$(UV_RUN) python -c "import json; from app.main import app; print(json.dumps(app.openapi()))" \
		| (cd frontend && npx --no-install openapi-typescript -o src/api/schema.d.ts)
