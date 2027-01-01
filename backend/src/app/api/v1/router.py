from fastapi import APIRouter

from app.ai.router import router as ai_router
from app.modules.auth.router import router as auth_router
from app.modules.conversations.router import (
    project_router as project_conversations_router,
)
from app.modules.conversations.router import router as conversations_router
from app.modules.documents.routers.documents import (
    project_router as project_documents_router,
)
from app.modules.documents.routers.documents import router as documents_router
from app.modules.documents.routers.processing import router as processing_router
from app.modules.jobs.router import project_router as project_jobs_router
from app.modules.jobs.router import router as jobs_router
from app.modules.projects.router import router as projects_router
from app.modules.rag.router import router as rag_router

api_router = APIRouter()
api_router.include_router(auth_router, prefix="/auth", tags=["Authentication"])
api_router.include_router(projects_router, prefix="/projects", tags=["Projects"])
api_router.include_router(
    project_documents_router, prefix="/projects", tags=["Projects"]
)
api_router.include_router(rag_router, prefix="/projects", tags=["Retrieval"])
api_router.include_router(
    project_conversations_router, prefix="/projects", tags=["Chat"]
)
api_router.include_router(conversations_router, prefix="/conversations", tags=["Chat"])
api_router.include_router(documents_router, prefix="/documents", tags=["Documents"])
api_router.include_router(processing_router, tags=["Processing"])
api_router.include_router(project_jobs_router, prefix="/projects", tags=["Jobs"])
api_router.include_router(jobs_router, prefix="/jobs", tags=["Jobs"])
api_router.include_router(ai_router)
