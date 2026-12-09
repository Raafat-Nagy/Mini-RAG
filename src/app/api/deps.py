import asyncio
from typing import Annotated, cast

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.model_runtime import ModelRuntime
from app.config.settings import Settings, get_settings
from app.db.session import get_db_session, get_engine
from app.exceptions.auth import UnauthorizedError
from app.exceptions.infrastructure import DatabaseNotConfiguredError
from app.infrastructure.vector_db import VectorStore
from app.infrastructure.vector_db.factory import build_vector_store
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.processing_repository import ProcessingRepository
from app.repositories.project_repository import ProjectRepository
from app.repositories.user_repository import UserRepository
from app.schemas.auth import UserData
from app.services.auth_service import AuthService
from app.services.document_ingestion import DocumentIngestionService
from app.services.document_processing import DocumentProcessingService
from app.services.embedding_service import EmbeddingService
from app.services.project_service import ProjectService
from app.services.rag_service import RagService
from app.services.retrieval_service import RetrievalService

SettingsDep = Annotated[Settings, Depends(get_settings)]
DbSessionDep = Annotated[AsyncSession, Depends(get_db_session, scope="function")]
_bearer_scheme = HTTPBearer(auto_error=False)


def require_debug(settings: SettingsDep) -> None:
    if not settings.debug:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")


RequireDebugDep = Annotated[None, Depends(require_debug)]


def get_model_runtime(request: Request) -> ModelRuntime:
    return request.app.state.model_runtime


ModelRuntimeDep = Annotated[ModelRuntime, Depends(get_model_runtime)]


def get_chat_model(runtime: ModelRuntimeDep) -> BaseChatModel:
    return runtime.get_chat_model()


def get_embeddings(runtime: ModelRuntimeDep) -> Embeddings:
    return runtime.get_embeddings()


ChatModelDep = Annotated[BaseChatModel, Depends(get_chat_model)]
EmbeddingsDep = Annotated[Embeddings, Depends(get_embeddings)]


def get_auth_service(
    session: DbSessionDep,
    settings: SettingsDep,
) -> AuthService:
    return AuthService(UserRepository(session), settings)


AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]


def get_project_service(session: DbSessionDep) -> ProjectService:
    return ProjectService(ProjectRepository(session))


ProjectServiceDep = Annotated[ProjectService, Depends(get_project_service)]


async def get_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)
    ],
    service: AuthServiceDep,
) -> UserData:
    if credentials is None:
        raise UnauthorizedError()
    return await service.get_user_from_access_token(credentials.credentials)


CurrentUserDep = Annotated[UserData, Depends(get_current_user)]


def get_document_ingestion_service(
    session: DbSessionDep,
    settings: SettingsDep,
) -> DocumentIngestionService:
    return DocumentIngestionService(
        settings,
        ProjectRepository(session),
        DocumentRepository(session),
    )


def get_document_processing_service(
    session: DbSessionDep,
    settings: SettingsDep,
) -> DocumentProcessingService:
    return DocumentProcessingService(
        settings,
        DocumentRepository(session),
        ProcessingRepository(session),
        ProjectRepository(session),
    )


_vector_store_lock = asyncio.Lock()


async def get_vector_store(
    request: Request,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> VectorStore:
    """Build the vector store once per app and reuse it."""
    store = getattr(request.app.state, "vector_store", None)
    if store is not None:
        return cast(VectorStore, store)

    async with _vector_store_lock:
        store = getattr(request.app.state, "vector_store", None)
        if store is None:
            if not settings.database_url:
                raise DatabaseNotConfiguredError()
            store = await build_vector_store(
                engine=get_engine(settings.database_url),
                embeddings=embeddings,
                settings=settings,
            )
            request.app.state.vector_store = store
    return cast(VectorStore, store)


VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]


def get_embedding_service(
    session: DbSessionDep,
    store: VectorStoreDep,
    runtime: ModelRuntimeDep,
    projects: ProjectServiceDep,
) -> EmbeddingService:
    return EmbeddingService(
        chunks=ChunkRepository(session),
        store=store,
        runtime=runtime,
        projects=projects,
    )


def get_retrieval_service(
    session: DbSessionDep,
    store: VectorStoreDep,
    projects: ProjectServiceDep,
    settings: SettingsDep,
) -> RetrievalService:
    return RetrievalService(
        chunks=ChunkRepository(session),
        store=store,
        projects=projects,
        settings=settings,
    )


EmbeddingServiceDep = Annotated[EmbeddingService, Depends(get_embedding_service)]
RetrievalServiceDep = Annotated[RetrievalService, Depends(get_retrieval_service)]


def get_rag_service(
    session: DbSessionDep,
    store: VectorStoreDep,
    projects: ProjectServiceDep,
    chat_model: ChatModelDep,
    settings: SettingsDep,
) -> RagService:
    return RagService(
        retrieval=RetrievalService(
            chunks=ChunkRepository(session),
            store=store,
            projects=projects,
            settings=settings,
        ),
        chat_model=chat_model,
        settings=settings,
    )


RagServiceDep = Annotated[RagService, Depends(get_rag_service)]

DocumentIngestionServiceDep = Annotated[
    DocumentIngestionService, Depends(get_document_ingestion_service)
]
DocumentProcessingServiceDep = Annotated[
    DocumentProcessingService, Depends(get_document_processing_service)
]

__all__ = [
    "AuthServiceDep",
    "ChatModelDep",
    "CurrentUserDep",
    "DbSessionDep",
    "DocumentIngestionServiceDep",
    "DocumentProcessingServiceDep",
    "EmbeddingServiceDep",
    "EmbeddingsDep",
    "ModelRuntimeDep",
    "ProjectServiceDep",
    "RagServiceDep",
    "RequireDebugDep",
    "RetrievalServiceDep",
    "SettingsDep",
    "VectorStoreDep",
    "get_auth_service",
    "get_current_user",
    "get_document_ingestion_service",
    "get_document_processing_service",
    "get_embedding_service",
    "get_project_service",
    "get_rag_service",
    "get_retrieval_service",
    "get_settings",
    "get_vector_store",
    "require_debug",
]
