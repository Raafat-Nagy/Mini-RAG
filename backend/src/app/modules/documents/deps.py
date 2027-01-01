from typing import Annotated

from fastapi import Depends

from app.api.deps import DbSessionDep, SettingsDep
from app.modules.documents.repositories.document import DocumentRepository
from app.modules.documents.repositories.processing import ProcessingRepository
from app.modules.documents.services.ingestion import DocumentIngestionService
from app.modules.documents.services.processing import DocumentProcessingService
from app.modules.projects.public import ProjectAccess
from app.modules.rag.public import VectorCleanup


def get_document_ingestion_service(
    session: DbSessionDep,
    settings: SettingsDep,
) -> DocumentIngestionService:
    return DocumentIngestionService(
        settings,
        ProjectAccess(session),
        DocumentRepository(session),
        delete_vectors=VectorCleanup(session, settings).delete_chunks,
    )


def get_document_processing_service(
    session: DbSessionDep,
    settings: SettingsDep,
) -> DocumentProcessingService:
    return DocumentProcessingService(
        settings,
        DocumentRepository(session),
        ProcessingRepository(session),
        ProjectAccess(session),
    )


DocumentIngestionServiceDep = Annotated[
    DocumentIngestionService, Depends(get_document_ingestion_service)
]
DocumentProcessingServiceDep = Annotated[
    DocumentProcessingService, Depends(get_document_processing_service)
]
