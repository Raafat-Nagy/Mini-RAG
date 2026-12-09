import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import aiofiles
from fastapi import UploadFile

from app.config.settings import Settings
from app.exceptions.common import AppError
from app.exceptions.documents import (
    DocumentNotFoundError,
    FileTooLargeError,
    InvalidFileError,
)
from app.exceptions.infrastructure import FileStorageError
from app.exceptions.projects import ProjectNotFoundError
from app.models.document import Document
from app.repositories.document_repository import DocumentRepository
from app.repositories.project_repository import ProjectRepository
from app.schemas.document import DocumentData
from app.schemas.responses import (
    DEFAULT_PAGE_LIMIT,
    PaginatedData,
    UploadData,
)
from app.services.file_storage import sanitize_filename
from app.services.file_validation import FileValidator


class DocumentIngestionService:
    def __init__(
        self,
        settings: Settings,
        projects: ProjectRepository,
        documents: DocumentRepository,
    ) -> None:
        self.settings = settings
        self.projects = projects
        self.documents = documents
        self.file_validator = FileValidator()

    async def ingest(
        self,
        upload: UploadFile,
        *,
        project_id: UUID,
        owner_id: UUID,
    ) -> UploadData:
        project = await self.projects.get_by_id_for_owner_for_update(
            project_id, owner_id
        )
        if project is None:
            raise ProjectNotFoundError()

        extension = self.file_validator.validate_extension(upload.filename)
        storage_dir = self.settings.upload_dir.expanduser().resolve()
        try:
            storage_dir.mkdir(parents=True, exist_ok=True)

            # Stage the upload so failures never leave partial files behind.
            with TemporaryDirectory(
                prefix=".upload-", dir=storage_dir
            ) as temporary_dir:
                staged_file = Path(temporary_dir) / "original"
                size_bytes = await self._save_upload(upload, staged_file)
                self.file_validator.validate(staged_file, extension)

                file_id = str(uuid.uuid4())
                filename = sanitize_filename(upload.filename)
                stored_filename = f"{file_id}_{filename}"
                stored_path = storage_dir / stored_filename
                staged_file.replace(stored_path)
        except AppError:
            raise
        except OSError as exc:
            raise FileStorageError() from exc

        document = Document(
            id=UUID(file_id),
            project_id=project_id,
            original_filename=filename,
            stored_filename=stored_filename,
            storage_key=stored_filename,
            extension=extension,
            size_bytes=size_bytes,
            status="uploaded",
        )
        try:
            await self.documents.create(document)
        except Exception:
            try:
                stored_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                raise FileStorageError(
                    "The document record could not be saved and its file could not be removed."
                ) from cleanup_error
            raise

        self.documents.defer_file_cleanup(
            after_rollback=lambda: stored_path.unlink(missing_ok=True)
        )

        return UploadData(
            document_id=document.id,
            filename=filename,
            extension=extension,
            size_bytes=size_bytes,
        )

    async def get_document(self, document_id: UUID, owner_id: UUID) -> DocumentData:
        document = await self.documents.get_by_id_for_owner(document_id, owner_id)
        if document is None:
            raise DocumentNotFoundError()
        return DocumentData.model_validate(document)

    async def delete_document(self, document_id: UUID, owner_id: UUID) -> None:
        document = await self.documents.get_by_id_for_owner(document_id, owner_id)
        if document is None:
            raise DocumentNotFoundError()

        project = await self.projects.get_by_id_for_owner_for_update(
            document.project_id, owner_id
        )
        if project is None:
            raise DocumentNotFoundError()

        document = await self.documents.get_by_id_for_owner(document_id, owner_id)
        if document is None:
            raise DocumentNotFoundError()

        self._stage_source_file_for_deletion(document)
        await self.documents.delete(document)

    async def delete_project(self, project_id: UUID, owner_id: UUID) -> None:
        project = await self.projects.get_by_id_for_owner_for_update(
            project_id, owner_id
        )
        if project is None:
            raise ProjectNotFoundError()

        documents = await self.documents.list_all_for_project_for_owner(
            project_id, owner_id
        )
        for document in documents:
            self._stage_source_file_for_deletion(document)
        await self.projects.delete(project)

    def _stage_source_file_for_deletion(self, document: Document) -> None:
        storage_dir = self.settings.upload_dir.expanduser().resolve()
        storage_key = document.storage_key
        if Path(storage_key).is_absolute() or Path(storage_key).name != storage_key:
            raise FileStorageError("The stored document path is invalid.")

        original_path = (storage_dir / storage_key).resolve()
        if original_path.parent != storage_dir:
            raise FileStorageError("The stored document path is invalid.")
        if not original_path.exists():
            return
        if not original_path.is_file():
            raise FileStorageError("The stored document path is not a file.")

        staged_path = storage_dir / f".delete-{uuid.uuid4().hex}-{original_path.name}"
        try:
            original_path.replace(staged_path)
        except OSError as exc:
            raise FileStorageError(
                "The document file could not be staged for deletion."
            ) from exc

        def remove_staged_file() -> None:
            staged_path.unlink(missing_ok=True)

        def restore_staged_file() -> None:
            if staged_path.exists() and not original_path.exists():
                staged_path.replace(original_path)

        self.documents.defer_file_cleanup(
            after_commit=remove_staged_file,
            after_rollback=restore_staged_file,
        )

    async def list_for_project(
        self,
        project_id: UUID,
        owner_id: UUID,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> PaginatedData[DocumentData]:
        project = await self.projects.get_by_id_for_owner(project_id, owner_id)
        if project is None:
            raise ProjectNotFoundError()

        documents, total = await self.documents.list_for_project(
            project_id, owner_id, limit, offset
        )
        return PaginatedData[DocumentData](
            items=[DocumentData.model_validate(document) for document in documents],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def _save_upload(self, upload: UploadFile, destination: Path) -> int:
        size = 0
        try:
            async with aiofiles.open(destination, "wb") as output:
                while chunk := await upload.read(self.settings.upload_chunk_size):
                    size += len(chunk)
                    if size > self.settings.max_upload_size:
                        raise FileTooLargeError(self.settings.max_upload_size)
                    await output.write(chunk)
        except AppError:
            raise
        except OSError as exc:
            raise FileStorageError(
                "The uploaded file could not be written to temporary storage."
            ) from exc

        if size == 0:
            raise InvalidFileError("The uploaded file is empty.")
        return size
