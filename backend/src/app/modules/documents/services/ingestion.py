import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import aiofiles

from app.config.settings import Settings
from app.exceptions.infrastructure import FileStorageError
from app.modules.documents.exceptions import (
    DocumentNotFoundError,
    FileTooLargeError,
    InvalidFileError,
)
from app.modules.documents.models.document import Document
from app.modules.documents.repositories.document import DocumentRepository
from app.modules.documents.schemas.document import DocumentData, UploadData
from app.modules.documents.services.storage import (
    sanitize_filename,
    stage_source_file_for_deletion,
)
from app.modules.documents.services.validation import FileValidator
from app.modules.projects.public import ProjectAccess, ProjectNotFoundError
from app.pagination import DEFAULT_PAGE_LIMIT, PaginatedData

ReadChunk = Callable[[int], Awaitable[bytes]]


class DocumentIngestionService:
    def __init__(
        self,
        settings: Settings,
        projects: ProjectAccess,
        documents: DocumentRepository,
        *,
        delete_vectors: Callable[[UUID, list[UUID]], None],
    ) -> None:
        self.settings = settings
        self.projects = projects
        self.documents = documents
        self._delete_vectors = delete_vectors
        self.file_validator = FileValidator()

    async def ingest(
        self,
        *,
        filename: str | None,
        read: ReadChunk,
        project_id: UUID,
        owner_id: UUID,
    ) -> UploadData:
        await self.projects.require_owner(project_id, owner_id, for_update=True)

        # Validate the name that is stored: a later step reads its extension again.
        filename = sanitize_filename(filename)
        extension = self.file_validator.validate_extension(filename)
        storage_dir = self.settings.upload_dir.expanduser().resolve()
        try:
            storage_dir.mkdir(parents=True, exist_ok=True)

            # Stage the upload so failures never leave partial files behind.
            with TemporaryDirectory(
                prefix=".upload-", dir=storage_dir
            ) as temporary_dir:
                staged_file = Path(temporary_dir) / "original"
                size_bytes = await self._save_upload(read, staged_file)
                self.file_validator.validate(staged_file, extension)

                file_id = str(uuid.uuid4())
                stored_filename = f"{file_id}_{filename}"
                stored_path = storage_dir / stored_filename
                staged_file.replace(stored_path)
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

        try:
            await self.projects.require_owner(
                document.project_id, owner_id, for_update=True
            )
        except ProjectNotFoundError as exc:
            raise DocumentNotFoundError() from exc

        document = await self.documents.get_by_id_for_owner(document_id, owner_id)
        if document is None:
            raise DocumentNotFoundError()

        stage_source_file_for_deletion(
            self.documents, self.settings.upload_dir, document.storage_key
        )
        # Read the ids before the cascade removes the chunk rows.
        chunk_ids = await self.documents.list_chunk_ids(document.id)
        self._delete_vectors(document.project_id, chunk_ids)
        await self.documents.delete(document)

    async def list_for_project(
        self,
        project_id: UUID,
        owner_id: UUID,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> PaginatedData[DocumentData]:
        await self.projects.require_owner(project_id, owner_id)

        documents, total = await self.documents.list_for_project(
            project_id, owner_id, limit, offset
        )
        return PaginatedData[DocumentData](
            items=[DocumentData.model_validate(document) for document in documents],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def _save_upload(self, read: ReadChunk, destination: Path) -> int:
        size = 0
        try:
            async with aiofiles.open(destination, "wb") as output:
                while chunk := await read(self.settings.upload_chunk_size):
                    size += len(chunk)
                    if size > self.settings.max_upload_size:
                        raise FileTooLargeError(self.settings.max_upload_size)
                    await output.write(chunk)
        except OSError as exc:
            raise FileStorageError(
                "The uploaded file could not be written to temporary storage."
            ) from exc

        if size == 0:
            raise InvalidFileError("The uploaded file is empty.")
        return size
