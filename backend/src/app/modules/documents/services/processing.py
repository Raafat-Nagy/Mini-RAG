import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from langchain_core.documents import Document as LoadedDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config.settings import Settings
from app.modules.documents.exceptions import (
    DocumentError,
    DocumentNotFoundError,
    FileTooLargeError,
    InvalidFileError,
    InvalidProcessingConfigurationError,
    InvalidStoredFilenameError,
    UnsupportedFileTypeError,
)
from app.modules.documents.models.chunk import Chunk
from app.modules.documents.models.document import Document
from app.modules.documents.models.processing_run import ProcessingRun
from app.modules.documents.repositories.document import DocumentRepository
from app.modules.documents.repositories.processing import ProcessingRepository
from app.modules.documents.schemas.processing import (
    ChunkData,
    ChunkPreview,
    ProcessData,
    ProjectDocumentProcessItem,
    ProjectProcessData,
)
from app.modules.documents.services.validation import FileValidator
from app.modules.projects.public import ProjectAccess
from app.pagination import DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT, PaginatedData

DocumentLoaderFactory = Callable[[Path], list[LoadedDocument]]


def _load_pdf(path: Path) -> list[LoadedDocument]:
    with PdfReader(path) as reader:
        metadata = _pdf_metadata(reader)
        labels = reader.page_labels
        return [
            LoadedDocument(
                page_content=page.extract_text().strip(),
                metadata={**metadata, "page": number, "page_label": labels[number]},
            )
            for number, page in enumerate(reader.pages)
        ]


def _pdf_metadata(reader: PdfReader) -> dict[str, Any]:
    """The file's own details, with names such as "/CreationDate" in lower case."""
    metadata: dict[str, Any] = {
        "producer": "PyPDF",
        "creator": "PyPDF",
        "creationdate": "",
    }
    for key, value in (reader.metadata or {}).items():
        metadata[key.removeprefix("/").lower()] = str(value).strip()
    for key in ("creationdate", "moddate"):
        try:
            date = datetime.strptime(
                metadata.get(key, "").replace("'", ""), "D:%Y%m%d%H%M%S%z"
            )
        except ValueError:
            continue
        metadata[key] = date.isoformat()
    return {**metadata, "total_pages": len(reader.pages)}


def _load_text(path: Path) -> list[LoadedDocument]:
    return [LoadedDocument(page_content=path.read_text(encoding="utf-8-sig"))]


DOCUMENT_LOADERS: dict[str, DocumentLoaderFactory] = {
    ".pdf": _load_pdf,
    ".txt": _load_text,
}


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) else None


class DocumentLoader:
    def load(
        self,
        path: Path,
        extension: str,
        file_id: str,
        filename: str,
    ) -> list[LoadedDocument]:
        loader_factory = DOCUMENT_LOADERS.get(extension)
        if loader_factory is None:
            raise UnsupportedFileTypeError(tuple(DOCUMENT_LOADERS))

        try:
            documents = loader_factory(path)
        except Exception as exc:
            raise InvalidFileError("The document could not be loaded.") from exc

        if not any(document.page_content.strip() for document in documents):
            raise InvalidFileError("No extractable text was found in the document.")

        for document in documents:
            # PostgreSQL rejects NUL in text and jsonb, and some PDFs contain it.
            document.page_content = document.page_content.replace("\x00", "")
            document.metadata = {
                key: value.replace("\x00", "") if isinstance(value, str) else value
                for key, value in document.metadata.items()
            }
            document.metadata["source"] = filename
            document.metadata["file_id"] = file_id
            document.metadata["filename"] = filename
            document.metadata["extension"] = extension

        return documents


def split_documents(
    documents: list[LoadedDocument],
    chunk_size: int,
    chunk_overlap: int,
) -> list[LoadedDocument]:
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and larger than chunk_overlap")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index

    return chunks


def load_and_split_document(
    path: Path,
    extension: str,
    file_id: str,
    filename: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[LoadedDocument]:
    documents = DocumentLoader().load(path, extension, file_id, filename)
    return split_documents(documents, chunk_size, chunk_overlap)


def resolve_chunk_config(
    settings: Settings, chunk_size: int | None, chunk_overlap: int | None
) -> tuple[int, int]:
    """Apply the default chunk settings and reject an invalid combination."""
    size = settings.chunk_size if chunk_size is None else chunk_size
    overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    if size <= 0 or overlap < 0 or overlap >= size:
        raise InvalidProcessingConfigurationError()
    return size, overlap


class DocumentProcessingService:
    def __init__(
        self,
        settings: Settings,
        documents: DocumentRepository,
        processing: ProcessingRepository,
        projects: ProjectAccess,
    ) -> None:
        self.settings = settings
        self.documents = documents
        self.processing = processing
        self.projects = projects
        self.file_validator = FileValidator()

    async def get_project_id(self, document_id: UUID, owner_id: UUID) -> UUID:
        document = await self.documents.get_by_id_for_owner(document_id, owner_id)
        if document is None:
            raise DocumentNotFoundError()
        return document.project_id

    async def process(
        self,
        document_id: UUID,
        owner_id: UUID,
        *,
        mode: Literal["pending", "all"] = "pending",
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> ProcessData:
        config = resolve_chunk_config(self.settings, chunk_size, chunk_overlap)
        document = await self.documents.get_by_id_for_owner(document_id, owner_id)
        if document is None:
            raise DocumentNotFoundError()
        return await self._process_document(
            document,
            owner_id,
            config,
            force=mode == "all",
        )

    async def process_project(
        self,
        project_id: UUID,
        owner_id: UUID,
        *,
        mode: Literal["pending", "all"] = "pending",
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        document_ids: list[UUID] | None = None,
        after_document: Callable[[], Awaitable[None]] | None = None,
    ) -> ProjectProcessData:
        config = resolve_chunk_config(self.settings, chunk_size, chunk_overlap)
        await self.projects.require_owner(project_id, owner_id)

        processed_count = 0
        skipped_count = 0
        failed_count = 0
        results: list[ProjectDocumentProcessItem] = []
        total_documents = 0
        offset = 0

        while True:
            documents, total_documents = await self.documents.list_for_project(
                project_id,
                owner_id,
                limit=MAX_PAGE_LIMIT,
                offset=offset,
                document_ids=document_ids,
            )
            if not documents:
                break

            for document in documents:
                result = await self._process_document(
                    document,
                    owner_id,
                    config,
                    force=mode == "all",
                )
                if result.status == "processed":
                    processed_count += 1
                elif result.status == "skipped":
                    skipped_count += 1
                else:
                    failed_count += 1

                results.append(
                    ProjectDocumentProcessItem(
                        document_id=document.id,
                        status=result.status,
                        chunk_count=result.chunk_count,
                        error_code=result.error_code,
                    )
                )
                if after_document is not None:
                    await after_document()

            offset += len(documents)
            if offset >= total_documents:
                break

        return ProjectProcessData(
            project_id=project_id,
            total_documents=total_documents,
            processed_count=processed_count,
            skipped_count=skipped_count,
            failed_count=failed_count,
            mode=mode,
            results=results,
        )

    async def _process_document(
        self,
        document: Document,
        owner_id: UUID,
        config: tuple[int, int],
        *,
        force: bool,
    ) -> ProcessData:
        chunk_size, chunk_overlap = config
        started_at = datetime.now(UTC)
        try:
            file_id = self._validate_stored_filename(document.stored_filename)
            if (
                document.id != file_id
                or document.storage_key != document.stored_filename
            ):
                raise InvalidStoredFilenameError()
            source_hash = await asyncio.to_thread(
                self._hash_source, document.storage_key
            )
        except DocumentError as exc:
            return await self._failed_result(document, exc)

        current_run = await self.processing.get_current_run_for_document(
            document.id, owner_id
        )
        if (
            not force
            and current_run is not None
            and current_run.source_hash == source_hash
            and current_run.chunk_size == chunk_size
            and current_run.chunk_overlap == chunk_overlap
        ):
            await self.documents.mark_processed(document)
            return await self._existing_result(document, current_run)

        try:
            filename, extension, chunks = await asyncio.to_thread(
                self._load_chunks,
                document.storage_key,
                str(document.id),
                chunk_size,
                chunk_overlap,
            )
        except DocumentError as exc:
            return await self._failed_result(document, exc)

        try:
            if (
                await asyncio.to_thread(self._hash_source, document.storage_key)
                != source_hash
            ):
                raise InvalidFileError(
                    "The source file changed during processing; retry the request."
                )
        except DocumentError as exc:
            return await self._failed_result(document, exc)

        finished_at = datetime.now(UTC)
        run = ProcessingRun(
            id=uuid4(),
            document_id=document.id,
            status="completed",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source_hash=source_hash,
            chunk_count=len(chunks),
            started_at=started_at,
            finished_at=finished_at,
        )
        chunk_rows = [
            Chunk(
                processing_run_id=run.id,
                chunk_index=chunk.metadata["chunk_index"],
                content=chunk.page_content,
                metadata_=dict(chunk.metadata),
            )
            for chunk in chunks
        ]
        await self.processing.replace_current_result(document.id, run, chunk_rows)
        await self.documents.mark_processed(document)

        return ProcessData(
            document_id=document.id,
            filename=filename,
            extension=extension,
            status="processed",
            chunk_count=len(chunks),
            chunks_preview=self._make_preview(chunks),
        )

    async def _existing_result(
        self, document: Document, run: ProcessingRun
    ) -> ProcessData:
        chunks, _ = await self.processing.list_chunks_for_run(run.id, limit=3, offset=0)
        preview = [
            ChunkPreview(
                chunk_index=chunk.chunk_index,
                page=_int_or_none(chunk.metadata_.get("page")),
                start_index=_int_or_none(chunk.metadata_.get("start_index")),
                text_preview=chunk.content[:200],
            )
            for chunk in chunks
        ]
        return ProcessData(
            document_id=document.id,
            filename=document.original_filename,
            extension=document.extension,
            status="skipped",
            chunk_count=run.chunk_count or 0,
            chunks_preview=preview,
        )

    async def _failed_result(
        self, document: Document, error: DocumentError
    ) -> ProcessData:
        await self.documents.mark_failed(document)
        return ProcessData(
            document_id=document.id,
            filename=document.original_filename,
            extension=document.extension,
            status="failed",
            chunk_count=0,
            chunks_preview=[],
            error_code=error.code.value,
        )

    @staticmethod
    def _make_preview(chunks: list[LoadedDocument]) -> list[ChunkPreview]:
        return [
            ChunkPreview(
                chunk_index=chunk.metadata["chunk_index"],
                page=chunk.metadata.get("page"),
                start_index=chunk.metadata.get("start_index"),
                text_preview=chunk.page_content[:200],
            )
            for chunk in chunks[:3]
        ]

    async def list_chunks(
        self,
        document_id: UUID,
        owner_id: UUID,
        limit: int = DEFAULT_PAGE_LIMIT,
        offset: int = 0,
    ) -> PaginatedData[ChunkData]:
        document = await self.documents.get_by_id_for_owner(document_id, owner_id)
        if document is None:
            raise DocumentNotFoundError()
        run = await self.processing.get_current_run_for_document(document.id, owner_id)
        if run is None:
            return PaginatedData[ChunkData](
                items=[], total=0, limit=limit, offset=offset
            )
        chunks, total = await self.processing.list_chunks_for_run(run.id, limit, offset)
        return PaginatedData[ChunkData](
            items=[ChunkData.model_validate(chunk) for chunk in chunks],
            total=total,
            limit=limit,
            offset=offset,
        )

    def _source_path(self, storage_key: str) -> tuple[Path, str]:
        storage_dir = self.settings.upload_dir.expanduser().resolve()
        try:
            path = (storage_dir / storage_key).resolve()
        except (OSError, ValueError) as exc:
            raise InvalidStoredFilenameError() from exc

        if path.parent != storage_dir:
            raise InvalidStoredFilenameError()
        if not path.is_file():
            raise DocumentNotFoundError()

        extension = self.file_validator.validate_extension(path.name)
        size_bytes = path.stat().st_size
        if size_bytes == 0:
            raise InvalidFileError("The document is empty.")
        if size_bytes > self.settings.max_upload_size:
            raise FileTooLargeError(self.settings.max_upload_size)
        return path, extension

    def _hash_source(self, storage_key: str) -> str:
        path, _ = self._source_path(storage_key)
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(64 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _load_chunks(
        self,
        storage_key: str,
        file_id: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> tuple[str, str, list[LoadedDocument]]:
        path, extension = self._source_path(storage_key)
        self.file_validator.validate(path, extension)

        filename = path.name.removeprefix(f"{file_id}_")
        chunks = load_and_split_document(
            path,
            extension,
            file_id,
            filename,
            chunk_size,
            chunk_overlap,
        )
        return filename, extension, chunks

    @staticmethod
    def _validate_stored_filename(stored_filename: str) -> UUID:
        file_id, separator, filename = stored_filename.partition("_")
        if (
            not separator
            or not filename
            or Path(stored_filename).name != stored_filename
        ):
            raise InvalidStoredFilenameError()

        try:
            return UUID(file_id)
        except ValueError as exc:
            raise InvalidStoredFilenameError() from exc
