"""Register all mappings before SQLAlchemy resolves cross-module relationships.

The application and Alembic share this registry. Only the models are loaded here,
not the routers, services, or optional vector providers.
"""

# ruff: noqa: F401
import app.modules.auth.models
import app.modules.conversations.models
import app.modules.documents.models
import app.modules.jobs.models
import app.modules.projects.models
import app.modules.rag.models
