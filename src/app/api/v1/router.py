from fastapi import APIRouter

from app.api.v1.endpoints.auth import router as auth_router
from app.api.v1.endpoints.chat import router as chat_router
from app.api.v1.endpoints.documents import router as documents_router
from app.api.v1.endpoints.embeddings import router as embeddings_router
from app.api.v1.endpoints.processing import router as processing_router
from app.api.v1.endpoints.projects import router as projects_router
from app.api.v1.endpoints.retrieval import router as retrieval_router

api_router = APIRouter()
api_router.include_router(auth_router, prefix="/auth", tags=["Authentication"])
api_router.include_router(projects_router, prefix="/projects", tags=["Projects"])
api_router.include_router(retrieval_router, prefix="/projects", tags=["Retrieval"])
api_router.include_router(documents_router, prefix="/documents", tags=["Documents"])
api_router.include_router(processing_router, tags=["Processing"])
api_router.include_router(embeddings_router, prefix="/embeddings", tags=["Embeddings"])
api_router.include_router(chat_router, prefix="/chat", tags=["Chat"])
