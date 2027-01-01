import asyncio
from datetime import UTC, datetime
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient
from langchain_core.documents import Document as LoadedDocument
from pypdf import PdfWriter

from app.config.settings import Settings, get_settings
from app.exceptions.common import AppError, ErrorCode
from app.main import app
from app.modules.auth.deps import get_auth_service
from app.modules.auth.public import UnauthorizedError, UserData
from app.modules.documents.deps import (
    get_document_ingestion_service,
    get_document_processing_service,
)
from app.modules.documents.models.chunk import Chunk
from app.modules.documents.models.document import Document
from app.modules.documents.models.processing_run import ProcessingRun
from app.modules.documents.repositories.document import DocumentRepository
from app.modules.documents.repositories.processing import ProcessingRepository
from app.modules.documents.schemas.processing import PROCESS_TASK
from app.modules.documents.services import processing
from app.modules.documents.services.ingestion import DocumentIngestionService
from app.modules.documents.services.processing import (
    DocumentProcessingService,
    split_documents,
)
from app.modules.documents.services.storage import (
    sanitize_filename,
    stage_project_files_for_deletion,
)
from app.modules.jobs.deps import get_job_service
from app.modules.jobs.schemas import JobData
from app.modules.projects.deps import get_project_service
from app.modules.projects.models import Project
from app.modules.projects.public import ProjectNotFoundError
from app.modules.projects.repository import ProjectRepository
from app.modules.projects.service import ProjectService

TEST_USER_ID = UUID("00000000-0000-0000-0000-000000000001")
TEST_PROJECT_ID = UUID("00000000-0000-0000-0000-000000000002")
OTHER_USER_ID = UUID("00000000-0000-0000-0000-000000000003")
TEST_TOKEN = "document-test-token"
OTHER_TOKEN = "other-document-test-token"
TEST_USER = UserData(
    id=TEST_USER_ID,
    email="documents@example.com",
    created_at=datetime.now(UTC),
)
OTHER_USER = UserData(
    id=OTHER_USER_ID,
    email="other@example.com",
    created_at=datetime.now(UTC),
)


class FakeAuthService:
    async def get_user_from_access_token(self, token: str) -> UserData:
        if token == TEST_TOKEN:
            return TEST_USER
        if token == OTHER_TOKEN:
            return OTHER_USER
        raise UnauthorizedError()


class InMemoryProjectRepository(ProjectRepository):
    def __init__(self) -> None:
        self.deleted = False
        self.documents = None

    async def get_by_id_for_owner(
        self, project_id: UUID, owner_id: UUID, *, for_update: bool = False
    ) -> Project | None:
        if self.deleted or project_id != TEST_PROJECT_ID or owner_id != TEST_USER_ID:
            return None
        now = datetime.now(UTC)
        return Project(
            id=TEST_PROJECT_ID,
            owner_user_id=TEST_USER_ID,
            name="Test project",
            description=None,
            created_at=now,
            updated_at=now,
        )

    async def require_owner(
        self, project_id: UUID, owner_id: UUID, *, for_update: bool = False
    ) -> None:
        if (
            await self.get_by_id_for_owner(project_id, owner_id, for_update=for_update)
            is None
        ):
            raise ProjectNotFoundError()

    async def delete(self, project: Project) -> None:
        self.deleted = True
        if self.documents is not None:
            self.documents.documents.clear()


class InMemoryDocumentRepository(DocumentRepository):
    def __init__(self) -> None:
        self.documents: dict[str, Document] = {}
        self.chunk_ids: list[UUID] = []

    async def create(self, document: Document) -> Document:
        document.created_at = datetime.now(UTC)
        self.documents[document.stored_filename] = document
        return document

    async def get_by_id_for_owner(
        self, document_id: UUID, owner_id: UUID
    ) -> Document | None:
        document = next(
            (item for item in self.documents.values() if item.id == document_id), None
        )
        if owner_id != TEST_USER_ID or document is None:
            return None
        if document.project_id != TEST_PROJECT_ID:
            return None
        return document

    async def list_all_for_project_for_owner(
        self, project_id: UUID, owner_id: UUID
    ) -> list[Document]:
        if project_id != TEST_PROJECT_ID or owner_id != TEST_USER_ID:
            return []
        return list(self.documents.values())

    async def list_chunk_ids(self, document_id: UUID) -> list[UUID]:
        return self.chunk_ids

    async def delete(self, document: Document) -> None:
        self.documents.pop(document.stored_filename, None)

    def defer_file_cleanup(self, *, after_commit=None, after_rollback=None) -> None:
        if after_commit is not None:
            after_commit()

    async def list_for_project(
        self, project_id, owner_id, limit, offset, document_ids=None
    ) -> tuple[list[Document], int]:
        if project_id != TEST_PROJECT_ID or owner_id != TEST_USER_ID:
            return [], 0
        documents = sorted(
            (
                item
                for item in self.documents.values()
                if document_ids is None or item.id in document_ids
            ),
            key=lambda item: (item.created_at, str(item.id)),
            reverse=True,
        )
        return documents[offset : offset + limit], len(documents)

    async def mark_processed(self, document: Document) -> Document:
        document.status = "processed"
        return document

    async def mark_failed(self, document: Document) -> Document:
        document.status = "failed"
        return document


class InMemoryProcessingRepository(ProcessingRepository):
    def __init__(self) -> None:
        self.runs: list[ProcessingRun] = []
        self.chunks: list[Chunk] = []

    async def get_current_run_for_document(
        self, document_id: UUID, owner_id: UUID
    ) -> ProcessingRun | None:
        if owner_id != TEST_USER_ID:
            return None
        return next(
            (run for run in self.runs if run.document_id == document_id),
            None,
        )

    async def replace_current_result(
        self, document_id: UUID, run: ProcessingRun, chunks: list[Chunk]
    ) -> ProcessingRun:
        old_run_ids = {item.id for item in self.runs if item.document_id == document_id}
        self.runs = [item for item in self.runs if item.document_id != document_id]
        self.chunks = [
            chunk for chunk in self.chunks if chunk.processing_run_id not in old_run_ids
        ]
        run.created_at = datetime.now(UTC)
        self.runs.append(run)
        for chunk in chunks:
            chunk.id = uuid4()
            chunk.created_at = datetime.now(UTC)
        self.chunks.extend(chunks)
        return run

    async def list_chunks_for_run(
        self, run_id: UUID, limit: int, offset: int
    ) -> tuple[list[Chunk], int]:
        chunks = sorted(
            (chunk for chunk in self.chunks if chunk.processing_run_id == run_id),
            key=lambda chunk: chunk.chunk_index,
        )
        return chunks[offset : offset + limit], len(chunks)


class InlineJobs:
    """Runs the queued processing immediately, as the worker would."""

    def __init__(self, service: DocumentProcessingService) -> None:
        self.service = service

    async def submit(self, project_id, owner_id, *, kind, steps, params) -> JobData:
        options = dict(params[PROCESS_TASK])
        document_id = options.pop("document_id", None)
        if document_id is None:
            ids = options.pop("document_ids")
            options["document_ids"] = ids and [UUID(value) for value in ids]
            result = await self.service.process_project(project_id, owner_id, **options)
        else:
            result = await self.service.process(UUID(document_id), owner_id, **options)
        return JobData(
            id=uuid4(),
            project_id=project_id,
            kind=kind,
            status="done",
            steps=steps,
            step=steps[-1],
            params=params,
            attempts=1,
            result={PROCESS_TASK: result.model_dump(mode="json")},
            created_at=datetime.now(UTC),
        )


def client_for(
    directory: Path,
    max_size: int = 1024,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> TestClient:
    settings = Settings(
        upload_dir=directory,
        max_upload_size=max_size,
        upload_chunk_size=7,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    project_repository = InMemoryProjectRepository()
    document_repository = InMemoryDocumentRepository()
    project_repository.documents = document_repository
    processing_repository = InMemoryProcessingRepository()
    delete_project_vectors, delete_document_vectors = Mock(), Mock()
    app.state.test_delete_project_vectors = delete_project_vectors
    app.state.test_delete_document_vectors = delete_document_vectors
    app.dependency_overrides[get_auth_service] = lambda: FakeAuthService()
    app.dependency_overrides[get_project_service] = lambda: ProjectService(
        project_repository,
        stage_files=partial(
            stage_project_files_for_deletion, document_repository, directory
        ),
        delete_vectors=delete_project_vectors,
    )
    app.dependency_overrides[get_document_ingestion_service] = lambda: (
        DocumentIngestionService(
            settings,
            project_repository,
            document_repository,
            delete_vectors=delete_document_vectors,
        )
    )
    processing_service = DocumentProcessingService(
        settings, document_repository, processing_repository, project_repository
    )
    app.dependency_overrides[get_document_processing_service] = lambda: (
        processing_service
    )
    app.dependency_overrides[get_job_service] = lambda: InlineJobs(processing_service)
    app.state.test_document_repository = document_repository
    app.state.test_processing_repository = processing_repository
    return TestClient(app, headers={"Authorization": f"Bearer {TEST_TOKEN}"})


def step_result(response) -> dict:
    """The outcome of the processing step of a finished job."""
    return response.json()["data"]["result"][PROCESS_TASK]


def stored_filename_for_document(document_id: UUID | str) -> str:
    document_id = UUID(str(document_id))
    return next(
        document.stored_filename
        for document in app.state.test_document_repository.documents.values()
        if document.id == document_id
    )


def make_text_pdf() -> bytes:
    newline = bytes([10])
    stream = b"BT /F1 12 Tf 72 720 Td (Hello PDF) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
        b"<< /Length "
        + str(len(stream)).encode()
        + b" >>"
        + newline
        + b"stream"
        + newline
        + stream
        + newline
        + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    pdf = bytearray(b"%PDF-1.4" + newline)
    offsets = [0]
    for number, content in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(
            f"{number} 0 obj".encode()
            + newline
            + content
            + newline
            + b"endobj"
            + newline
        )

    xref_offset = len(pdf)
    pdf.extend(b"xref" + newline + b"0 6" + newline + b"0000000000 65535 f " + newline)
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n ".encode() + newline)
    pdf.extend(
        b"trailer"
        + newline
        + b"<< /Size 6 /Root 1 0 R >>"
        + newline
        + b"startxref"
        + newline
        + str(xref_offset).encode()
        + newline
        + b"%%EOF"
        + newline
    )
    return bytes(pdf)


def test_split_documents_preserves_metadata_and_adds_chunk_indexes() -> None:
    source = LoadedDocument(
        page_content="x" * 2500,
        metadata={"file_id": "test-file", "page": 0},
    )

    chunks = split_documents([source], chunk_size=1000, chunk_overlap=100)

    assert len(chunks) == 3
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == [0, 1, 2]
    assert all(chunk.metadata["file_id"] == "test-file" for chunk in chunks)
    assert all(chunk.metadata["page"] == 0 for chunk in chunks)
    assert chunks[0].metadata["start_index"] == 0


def test_processing_request_openapi_documents_optional_chunk_settings() -> None:
    openapi = app.openapi()
    schema = openapi["components"]["schemas"]["ProcessingRequest"]
    for path in (
        "/api/v1/projects/{project_id}/documents/process",
        "/api/v1/documents/{document_id}/process",
        "/api/v1/projects/{project_id}/index",
    ):
        request_body = openapi["paths"][path]["post"]["requestBody"]
        assert not request_body.get("required", False)
        request_schema = request_body["content"]["application/json"]["schema"]
        name = "Project" if "/projects/" in path else ""
        assert request_schema["$ref"].endswith(f"/{name}ProcessingRequest")
        examples = openapi["paths"][path]["post"]["requestBody"]["content"][
            "application/json"
        ]["examples"]
        assert examples["pending_with_chunk_settings"]["value"] == {
            "mode": "pending",
            "chunk_size": 1000,
            "chunk_overlap": 200,
        }
    assert not {"chunk_size", "chunk_overlap"}.intersection(schema.get("required", []))
    assert schema["properties"]["chunk_size"]["anyOf"][0]["exclusiveMinimum"] == 0
    assert schema["properties"]["chunk_overlap"]["anyOf"][0]["minimum"] == 0
    assert "application setting" in schema["properties"]["chunk_size"]["description"]
    assert "smaller" in schema["properties"]["chunk_overlap"]["description"]


def test_processing_api_exposes_only_document_chunks_in_openapi() -> None:
    openapi = app.openapi()
    paths = openapi["paths"]
    expected = {
        ("/api/v1/documents/{document_id}", "get"),
        ("/api/v1/documents/{document_id}", "delete"),
        ("/api/v1/documents/{document_id}/process", "post"),
        ("/api/v1/documents/{document_id}/chunks", "get"),
        ("/api/v1/projects/{project_id}/documents/process", "post"),
    }
    assert all(method in paths[path] for path, method in expected)
    upload_responses = paths["/api/v1/documents/upload"]["post"]["responses"]
    assert "201" in upload_responses
    assert "200" not in upload_responses
    assert not any("processing-runs" in path for path in paths)
    assert not any("{chunk_id}" in path for path in paths)
    assert not any("{run_id}" in path for path in paths)
    assert not any("{stored_filename}" in path for path in paths)
    for name, schema in openapi["components"]["schemas"].items():
        assert "run_id" not in name.lower()
        assert "processing_run_id" not in schema.get("properties", {})
    for path, method in expected:
        path_parameter = "document_id" if "{document_id}" in path else "project_id"
        parameter = next(
            item
            for item in paths[path][method]["parameters"]
            if item["name"] == path_parameter
        )
        assert parameter["schema"]["format"] == "uuid"


def test_health_and_root_use_common_response_shape() -> None:
    with TestClient(app) as client:
        for path in ("/", "/health"):
            body = client.get(path).json()
            assert body["success"] is True
            assert body["error"] is None
            assert body["data"] is not None


def test_txt_upload_then_process_returns_chunk_preview() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            upload_response = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("../my document.txt", b"hello\r\nworld", "text/plain")},
            )
            assert upload_response.status_code == 201
            upload_data = upload_response.json()["data"]
            assert upload_data["filename"] == "my_document.txt"
            assert upload_data["extension"] == ".txt"
            assert upload_data["size_bytes"] == len(b"hello\r\nworld")
            assert "chunk_count" not in upload_data
            assert set(upload_data) == {
                "document_id",
                "filename",
                "extension",
                "size_bytes",
            }
            stored_filename = stored_filename_for_document(upload_data["document_id"])
            empty_chunks = client.get(
                f"/api/v1/documents/{upload_data['document_id']}/chunks"
            )

            process_response = client.post(
                f"/api/v1/documents/{upload_data['document_id']}/process"
            )
            documents_response = client.get(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents"
            )
            chunks_response = client.get(
                f"/api/v1/documents/{upload_data['document_id']}/chunks"
            )
            removed_runs_endpoint = client.get(
                f"/api/v1/documents/{upload_data['document_id']}/processing-runs"
            )
            removed_chunk_detail = client.get(
                f"/api/v1/documents/{upload_data['document_id']}/chunks/00000000-0000-0000-0000-000000000001"
            )

        assert documents_response.status_code == 200
        document_page = documents_response.json()["data"]
        assert document_page["total"] == 1
        assert document_page["items"][0]["id"] == upload_data["document_id"]
        assert "stored_filename" not in document_page["items"][0]
        assert document_page["items"][0]["status"] == "processed"
        assert empty_chunks.status_code == 200
        assert empty_chunks.json()["data"]["total"] == 0
        assert process_response.status_code == 202
        process_data = step_result(process_response)
        assert process_response.json()["data"]["kind"] == "process_document"
        assert process_data["document_id"] == upload_data["document_id"]
        assert process_data["chunk_count"] == 1
        assert process_data["chunks_preview"][0]["chunk_index"] == 0
        assert process_data["chunks_preview"][0]["text_preview"] == "hello\nworld"
        assert "processing_run_id" not in process_data
        assert app.state.test_processing_repository.runs[0].status == "completed"
        assert chunks_response.status_code == 200
        chunk_page = chunks_response.json()["data"]
        assert chunk_page["total"] == 1
        assert chunk_page["items"][0]["content"] == "hello\nworld"
        assert "processing_run_id" not in chunk_page["items"][0]
        assert removed_runs_endpoint.status_code == 404
        assert removed_chunk_detail.status_code == 404
        assert app.state.test_processing_repository.chunks[0].content == "hello\nworld"
        assert (directory / stored_filename).read_bytes() == b"hello\r\nworld"
        assert len(list(directory.iterdir())) == 1


def test_pdf_upload_then_process_preserves_page_metadata() -> None:
    pdf_content = make_text_pdf()
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            upload_response = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("sample.pdf", pdf_content, "application/pdf")},
            )
            upload_data = upload_response.json()["data"]
            stored_filename = stored_filename_for_document(upload_data["document_id"])
            process_response = client.post(
                f"/api/v1/documents/{upload_data['document_id']}/process"
            )

        assert upload_response.status_code == 201
        assert process_response.status_code == 202
        process_data = step_result(process_response)
        assert process_data["extension"] == ".pdf"
        assert process_data["chunk_count"] == 1
        assert process_data["chunks_preview"][0]["page"] == 0
        assert "Hello PDF" in process_data["chunks_preview"][0]["text_preview"]
        assert (directory / stored_filename).read_bytes() == pdf_content


def test_document_endpoints_require_auth_and_project_ownership() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            with TestClient(app) as anonymous_client:
                unauthenticated = anonymous_client.post(
                    "/api/v1/documents/upload",
                    data={"project_id": str(TEST_PROJECT_ID)},
                    files={"file": ("private.txt", b"secret", "text/plain")},
                )
            wrong_project = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(uuid4())},
                files={"file": ("private.txt", b"secret", "text/plain")},
            )
            hidden_project_processing = client.post(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process",
                headers={"Authorization": f"Bearer {OTHER_TOKEN}"},
            )

        assert unauthenticated.status_code == 401
        assert wrong_project.status_code == 404
        assert hidden_project_processing.status_code == 404
        assert list(directory.iterdir()) == []


def test_project_document_listing_is_paginated() -> None:
    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir)) as client:
            for index in range(3):
                response = client.post(
                    "/api/v1/documents/upload",
                    data={"project_id": str(TEST_PROJECT_ID)},
                    files={"file": (f"doc-{index}.txt", b"text", "text/plain")},
                )
                assert response.status_code == 201

            first_page = client.get(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents?limit=2&offset=1"
            )
            last_page = client.get(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents?limit=2&offset=2"
            )

        page_data = first_page.json()["data"]
        assert first_page.status_code == 200
        assert len(page_data["items"]) == 2
        assert page_data["total"] == 3
        assert page_data["limit"] == 2
        assert page_data["offset"] == 1
        assert len(last_page.json()["data"]["items"]) == 1
        assert last_page.json()["data"]["total"] == 3


def test_project_processing_supports_pending_and_explicit_all_modes() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            uploads = []
            for filename in ("first.txt", "second.txt"):
                response = client.post(
                    "/api/v1/documents/upload",
                    data={"project_id": str(TEST_PROJECT_ID)},
                    files={"file": (filename, b"project batch text", "text/plain")},
                )
                assert response.status_code == 201
                uploads.append(response.json()["data"])

            first_document_id, second_document_id = [
                item["document_id"] for item in uploads
            ]
            first_name = stored_filename_for_document(first_document_id)
            second_name = stored_filename_for_document(second_document_id)
            single = client.post(f"/api/v1/documents/{first_document_id}/process")
            incremental = client.post(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process"
            )
            old_run_ids = {run.id for run in app.state.test_processing_repository.runs}
            rebuilt = client.post(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process",
                json={"mode": "all"},
            )
            invalid_mode = client.post(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process",
                json={"mode": "everything"},
            )
            removed_endpoint = client.post(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents/reprocess"
            )

        assert single.status_code == 202
        assert incremental.status_code == 202
        incremental_data = incremental.json()["data"]["result"][PROCESS_TASK]
        assert incremental_data["total_documents"] == 2
        assert incremental_data["processed_count"] == 1
        assert incremental_data["skipped_count"] == 1
        assert incremental_data["failed_count"] == 0
        assert rebuilt.status_code == 202
        assert invalid_mode.status_code == 422
        assert removed_endpoint.status_code == 404
        rebuilt_data = rebuilt.json()["data"]["result"][PROCESS_TASK]
        assert rebuilt_data["mode"] == "all"
        assert rebuilt_data["processed_count"] == 2
        assert rebuilt_data["skipped_count"] == 0
        assert rebuilt_data["failed_count"] == 0
        runs = app.state.test_processing_repository.runs
        assert len(runs) == 2
        assert old_run_ids.isdisjoint({run.id for run in runs})
        assert {run.document_id for run in runs} == {
            UUID(item["document_id"]) for item in uploads
        }
        assert len(app.state.test_processing_repository.chunks) == 2
        assert {
            chunk.processing_run_id
            for chunk in app.state.test_processing_repository.chunks
        } == {run.id for run in runs}
        assert set(app.state.test_document_repository.documents) == {
            first_name,
            second_name,
        }
        assert (directory / first_name).is_file()
        assert (directory / second_name).is_file()


def test_a_project_job_can_be_limited_to_some_documents() -> None:
    with TemporaryDirectory() as directory, client_for(Path(directory)) as client:
        ids = [
            client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": (f"{number}.txt", b"some text", "text/plain")},
            ).json()["data"]["document_id"]
            for number in range(3)
        ]
        url = f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process"
        chosen = client.post(url, json={"document_ids": ids[:2]})
        empty = client.post(url, json={"document_ids": []})
        defaults = client.get("/api/v1/processing/defaults")

    data = chosen.json()["data"]["result"][PROCESS_TASK]
    assert {item["document_id"] for item in data["results"]} == set(ids[:2])
    assert empty.status_code == 422
    assert defaults.json()["data"] == {"chunk_size": 1000, "chunk_overlap": 150}


def test_pending_mode_skips_matching_result_and_replaces_on_config_change() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={
                    "file": (
                        "config.txt",
                        b"alpha beta gamma delta epsilon",
                        "text/plain",
                    )
                },
            )
            process_url = f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process"
            first = client.post(
                process_url, json={"chunk_size": 10, "chunk_overlap": 2}
            )
            first_run = app.state.test_processing_repository.runs[0]
            repeated = client.post(
                process_url, json={"chunk_size": 10, "chunk_overlap": 2}
            )
            changed_config = client.post(
                process_url, json={"chunk_size": 6, "chunk_overlap": 1}
            )

        assert upload.status_code == 201
        assert first.json()["data"]["result"][PROCESS_TASK]["processed_count"] == 1
        assert repeated.json()["data"]["result"][PROCESS_TASK]["skipped_count"] == 1
        assert all(
            "processing_run_id" not in item
            for item in repeated.json()["data"]["result"][PROCESS_TASK]["results"]
        )
        assert (
            changed_config.json()["data"]["result"][PROCESS_TASK]["processed_count"]
            == 1
        )
        assert len(app.state.test_processing_repository.runs) == 1
        latest_run = app.state.test_processing_repository.runs[0]
        assert latest_run.id != first_run.id
        assert (latest_run.chunk_size, latest_run.chunk_overlap) == (6, 1)
        assert {
            chunk.processing_run_id
            for chunk in app.state.test_processing_repository.chunks
        } == {latest_run.id}


def test_pending_mode_reprocesses_changed_source_content() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("changed.txt", b"original source", "text/plain")},
            )
            document_id = upload.json()["data"]["document_id"]
            stored_filename = stored_filename_for_document(document_id)
            process_url = f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process"
            first = client.post(process_url)
            first_run_id = app.state.test_processing_repository.runs[0].id
            (directory / stored_filename).write_bytes(b"updated source content")
            changed = client.post(process_url)

        assert first.json()["data"]["result"][PROCESS_TASK]["processed_count"] == 1
        assert changed.json()["data"]["result"][PROCESS_TASK]["processed_count"] == 1
        assert len(app.state.test_processing_repository.runs) == 1
        assert app.state.test_processing_repository.runs[0].id != first_run_id
        assert len(app.state.test_processing_repository.chunks) == (
            app.state.test_processing_repository.runs[0].chunk_count
        )


def test_failed_reprocessing_preserves_current_result_and_pending_retries() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("retry.txt", b"initial valid text", "text/plain")},
            )
            document_id = upload.json()["data"]["document_id"]
            stored_filename = stored_filename_for_document(document_id)
            process_url = f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process"
            initial = client.post(process_url)
            old_run = app.state.test_processing_repository.runs[0]
            old_chunks = list(app.state.test_processing_repository.chunks)
            (directory / stored_filename).write_bytes(bytes([255]))
            failed = client.post(process_url)
            failed_status = app.state.test_document_repository.documents[
                stored_filename
            ].status
            runs_after_failure = list(app.state.test_processing_repository.runs)
            chunks_after_failure = list(app.state.test_processing_repository.chunks)
            (directory / stored_filename).write_bytes(b"fixed valid content")
            retried = client.post(process_url)

        assert initial.json()["data"]["result"][PROCESS_TASK]["processed_count"] == 1
        assert failed.json()["data"]["result"][PROCESS_TASK]["failed_count"] == 1
        assert failed_status == "failed"
        assert (
            failed.json()["data"]["result"][PROCESS_TASK]["results"][0]["error_code"]
            == "invalid_file"
        )
        assert runs_after_failure == [old_run]
        assert chunks_after_failure == old_chunks
        assert retried.json()["data"]["result"][PROCESS_TASK]["processed_count"] == 1
        assert (
            app.state.test_document_repository.documents[stored_filename].status
            == "processed"
        )
        assert len(app.state.test_processing_repository.runs) == 1
        assert app.state.test_processing_repository.runs[0].id != old_run.id
        assert all(
            chunk.processing_run_id == app.state.test_processing_repository.runs[0].id
            for chunk in app.state.test_processing_repository.chunks
        )


def test_pending_skips_matching_result_after_source_is_restored() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        original_content = b"source with a valid previous result"
        with client_for(directory) as client:
            upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("restore.txt", original_content, "text/plain")},
            )
            document_id = upload.json()["data"]["document_id"]
            stored_filename = stored_filename_for_document(document_id)
            process_url = f"/api/v1/documents/{document_id}/process"
            initial = client.post(process_url)
            old_run = app.state.test_processing_repository.runs[0]
            old_chunks = list(app.state.test_processing_repository.chunks)
            (directory / stored_filename).write_bytes(bytes([255]))
            failed = client.post(process_url)
            (directory / stored_filename).write_bytes(original_content)
            restored = client.post(process_url)

        assert step_result(initial)["status"] == "processed"
        assert step_result(failed)["status"] == "failed"
        assert step_result(restored)["status"] == "skipped"
        assert app.state.test_document_repository.documents[stored_filename].status == (
            "processed"
        )
        assert app.state.test_processing_repository.runs == [old_run]
        assert app.state.test_processing_repository.chunks == old_chunks


def test_single_document_processing_uses_config_and_keeps_only_current_result() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={
                    "file": ("single.txt", b"one two three four five six", "text/plain")
                },
            )
            process_url = (
                f"/api/v1/documents/{upload.json()['data']['document_id']}/process"
            )
            first = client.post(
                process_url,
                json={"chunk_size": 8, "chunk_overlap": 1},
            )
            first_run_id = app.state.test_processing_repository.runs[0].id
            repeated = client.post(
                process_url,
                json={"chunk_size": 8, "chunk_overlap": 1},
            )
            changed = client.post(
                process_url,
                json={"chunk_size": 5, "chunk_overlap": 0},
            )
            changed_run_id = app.state.test_processing_repository.runs[0].id
            forced = client.post(
                process_url,
                json={"mode": "all", "chunk_size": 5, "chunk_overlap": 0},
            )
            current_chunks = client.get(
                f"/api/v1/documents/{upload.json()['data']['document_id']}/chunks"
            )
            removed_runs = client.get(
                f"/api/v1/documents/{upload.json()['data']['document_id']}/processing-runs"
            )

        assert step_result(first)["status"] == "processed"
        assert step_result(repeated)["status"] == "skipped"
        assert step_result(changed)["status"] == "processed"
        assert step_result(forced)["status"] == "processed"
        assert current_chunks.status_code == 200
        assert current_chunks.json()["data"]["total"] == len(
            app.state.test_processing_repository.chunks
        )
        assert removed_runs.status_code == 404
        assert len(app.state.test_processing_repository.runs) == 1
        latest_run = app.state.test_processing_repository.runs[0]
        assert latest_run.id != first_run_id
        assert latest_run.id != changed_run_id
        assert (latest_run.chunk_size, latest_run.chunk_overlap) == (5, 0)
        assert all(
            chunk.processing_run_id == latest_run.id
            for chunk in app.state.test_processing_repository.chunks
        )


def test_processing_endpoints_use_settings_for_omitted_chunk_values() -> None:
    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir), chunk_size=23, chunk_overlap=5) as client:
            project_upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={
                    "file": ("project.txt", b"project processing text", "text/plain")
                },
            )
            project_process = client.post(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process"
            )
            single_upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("single.txt", b"single processing text", "text/plain")},
            )
            single_process = client.post(
                f"/api/v1/documents/{single_upload.json()['data']['document_id']}/process"
            )

        project_document_id = UUID(project_upload.json()["data"]["document_id"])
        single_document_id = UUID(single_upload.json()["data"]["document_id"])
        project_run = next(
            run
            for run in app.state.test_processing_repository.runs
            if run.document_id == project_document_id
        )
        single_run = next(
            run
            for run in app.state.test_processing_repository.runs
            if run.document_id == single_document_id
        )
        assert project_upload.status_code == 201
        assert single_upload.status_code == 201
        assert project_process.status_code == 202
        assert (
            project_process.json()["data"]["result"][PROCESS_TASK]["mode"] == "pending"
        )
        assert single_process.status_code == 202
        assert step_result(single_process)["status"] == "processed"
        assert (project_run.chunk_size, project_run.chunk_overlap) == (23, 5)
        assert (single_run.chunk_size, single_run.chunk_overlap) == (23, 5)


def test_both_processing_endpoints_pass_chunk_settings_to_splitter() -> None:
    source = b"abcdefghijklmnopqrst"
    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir)) as client:
            single_upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("single.txt", source, "text/plain")},
            )
            single_id = single_upload.json()["data"]["document_id"]
            settings = {"chunk_size": 5, "chunk_overlap": 1}
            single_result = client.post(
                f"/api/v1/documents/{single_id}/process",
                json=settings,
            )
            project_upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("project.txt", source, "text/plain")},
            )
            project_id = project_upload.json()["data"]["document_id"]
            project_result = client.post(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process",
                json=settings,
            )
            project_chunks = client.get(f"/api/v1/documents/{project_id}/chunks")
            single_chunks = client.get(f"/api/v1/documents/{single_id}/chunks")

        expected_chunks = ["abcde", "efghi", "ijklm", "mnopq", "qrst"]
        assert project_result.status_code == 202
        assert single_result.status_code == 202
        assert project_chunks.status_code == 200
        assert single_chunks.status_code == 200
        assert [
            chunk["content"] for chunk in project_chunks.json()["data"]["items"]
        ] == expected_chunks
        assert [
            chunk["content"] for chunk in single_chunks.json()["data"]["items"]
        ] == expected_chunks
        for run in app.state.test_processing_repository.runs:
            assert (run.chunk_size, run.chunk_overlap) == (5, 1)


def test_processing_validates_partial_overrides_against_settings() -> None:
    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir), chunk_size=10, chunk_overlap=3) as client:
            upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("partial-config.txt", b"text", "text/plain")},
            )
            document_id = upload.json()["data"]["document_id"]
            invalid_project = client.post(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process",
                json={"chunk_size": 2},
            )
            invalid_document = client.post(
                f"/api/v1/documents/{document_id}/process",
                json={"chunk_overlap": 10},
            )

        assert invalid_project.status_code == 422
        assert invalid_document.status_code == 422
        assert app.state.test_processing_repository.runs == []


def test_processing_rejects_invalid_resolved_chunk_configuration() -> None:
    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir)) as client:
            upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("invalid-config.txt", b"text", "text/plain")},
            )
            document_id = upload.json()["data"]["document_id"]
            invalid_project = client.post(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process",
                json={"chunk_size": 5, "chunk_overlap": 5},
            )
            invalid_document = client.post(
                f"/api/v1/documents/{document_id}/process",
                json={"chunk_size": 5, "chunk_overlap": 5},
            )
            zero_project_size = client.post(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process",
                json={"chunk_size": 0},
            )
            negative_document_overlap = client.post(
                f"/api/v1/documents/{document_id}/process",
                json={"chunk_overlap": -1},
            )

        assert invalid_project.status_code == 422
        assert invalid_document.status_code == 422
        assert zero_project_size.status_code == 422
        assert negative_document_overlap.status_code == 422
        assert app.state.test_processing_repository.runs == []


def test_project_processing_reports_invalid_files_and_records_failure() -> None:
    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir)) as client:
            good = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("good.txt", b"valid text", "text/plain")},
            )
            already_processed = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("existing.txt", b"already processed", "text/plain")},
            )
            client.post(
                f"/api/v1/documents/{already_processed.json()['data']['document_id']}/process"
            )
            bad = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={
                    "file": ("broken.pdf", b"%PDF-1.7 not a pdf", "application/pdf")
                },
            )
            result = client.post(
                f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process"
            )
            retry = client.post(f"/api/v1/projects/{TEST_PROJECT_ID}/documents/process")

        assert good.status_code == 201
        assert bad.status_code == 201
        assert result.status_code == 202
        result_data = result.json()["data"]["result"][PROCESS_TASK]
        assert result_data["processed_count"] == 1
        assert result_data["skipped_count"] == 1
        assert result_data["failed_count"] == 1
        assert {item["status"] for item in result_data["results"]} == {
            "processed",
            "skipped",
            "failed",
        }
        assert all("processing_run_id" not in item for item in result_data["results"])
        failed = next(
            item for item in result_data["results"] if item["status"] == "failed"
        )
        assert failed["error_code"] == "invalid_file"
        bad_name = stored_filename_for_document(bad.json()["data"]["document_id"])
        assert app.state.test_document_repository.documents[bad_name].status == "failed"
        assert all(
            run.status == "completed"
            for run in app.state.test_processing_repository.runs
        )
        assert len(app.state.test_processing_repository.runs) == 2
        assert retry.status_code == 202
        assert retry.json()["data"]["result"][PROCESS_TASK]["failed_count"] == 1
        assert retry.json()["data"]["result"][PROCESS_TASK]["skipped_count"] == 2


def test_document_delete_is_owner_scoped_and_removes_source_file() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("remove.txt", b"delete me", "text/plain")},
            )
            document_id = upload.json()["data"]["document_id"]
            stored_filename = stored_filename_for_document(document_id)
            original_path = directory / stored_filename
            detail = client.get(f"/api/v1/documents/{document_id}")
            hidden = client.delete(
                f"/api/v1/documents/{document_id}",
                headers={"Authorization": f"Bearer {OTHER_TOKEN}"},
            )
            assert original_path.is_file()
            app.state.test_delete_document_vectors.assert_not_called()
            chunk_ids = [uuid4(), uuid4()]
            app.state.test_document_repository.chunk_ids = chunk_ids
            deleted = client.delete(f"/api/v1/documents/{document_id}")
            missing = client.get(f"/api/v1/documents/{document_id}")

        assert upload.status_code == 201
        assert detail.status_code == 200
        assert detail.json()["data"]["id"] == str(document_id)
        assert "stored_filename" not in detail.json()["data"]
        assert hidden.status_code == 404
        assert deleted.status_code == 200
        assert deleted.json()["success"] is True
        assert missing.status_code == 404
        assert not original_path.exists()
        assert app.state.test_document_repository.documents == {}
        app.state.test_delete_document_vectors.assert_called_once_with(
            TEST_PROJECT_ID, chunk_ids
        )


def test_project_delete_removes_all_document_rows_and_source_files() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            uploads = [
                client.post(
                    "/api/v1/documents/upload",
                    data={"project_id": str(TEST_PROJECT_ID)},
                    files={"file": (f"doc-{index}.txt", b"source", "text/plain")},
                ).json()["data"]
                for index in range(2)
            ]
            stored_filenames = [
                stored_filename_for_document(item["document_id"]) for item in uploads
            ]
            hidden_delete = client.delete(
                f"/api/v1/projects/{TEST_PROJECT_ID}",
                headers={"Authorization": f"Bearer {OTHER_TOKEN}"},
            )
            assert all(
                (
                    directory / stored_filename_for_document(item["document_id"])
                ).is_file()
                for item in uploads
            )
            app.state.test_delete_project_vectors.assert_not_called()
            deleted = client.delete(f"/api/v1/projects/{TEST_PROJECT_ID}")
            hidden_project = client.get(f"/api/v1/projects/{TEST_PROJECT_ID}/documents")

        assert hidden_delete.status_code == 404
        assert deleted.status_code == 200
        assert deleted.json()["success"] is True
        assert hidden_project.status_code == 404
        assert app.state.test_document_repository.documents == {}
        assert all(not (directory / name).exists() for name in stored_filenames)
        assert list(directory.iterdir()) == []
        app.state.test_delete_project_vectors.assert_called_once_with(TEST_PROJECT_ID)


def test_user_cannot_access_another_users_document() -> None:
    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir)) as client:
            upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("private.txt", b"secret", "text/plain")},
            )
            document_id = upload.json()["data"]["document_id"]
            hidden_document = client.get(
                f"/api/v1/documents/{document_id}",
                headers={"Authorization": f"Bearer {OTHER_TOKEN}"},
            )
            owner_process = client.post(f"/api/v1/documents/{document_id}/process")
            hidden_chunks = client.get(
                f"/api/v1/documents/{document_id}/chunks",
                headers={"Authorization": f"Bearer {OTHER_TOKEN}"},
            )
            response = client.post(
                f"/api/v1/documents/{document_id}/process",
                headers={"Authorization": f"Bearer {OTHER_TOKEN}"},
            )

        assert upload.status_code == 201
        assert hidden_document.status_code == 404
        assert owner_process.status_code == 202
        assert hidden_chunks.status_code == 404
        assert response.status_code == 404
        assert response.json()["error"] == {"code": "not_found"}


def test_upload_removes_local_file_when_metadata_persistence_fails() -> None:
    class FailingDocumentRepository(DocumentRepository):
        def __init__(self) -> None:
            pass

        async def create(self, document: Document) -> Document:
            raise RuntimeError("database write failed")

    async def upload(directory: Path) -> None:
        service = DocumentIngestionService(
            Settings(upload_dir=directory),
            InMemoryProjectRepository(),
            FailingDocumentRepository(),
            delete_vectors=Mock(),
        )
        source = UploadFile(file=BytesIO(b"valid text"), filename="document.txt")
        with pytest.raises(RuntimeError, match="database write failed"):
            await service.ingest(
                filename=source.filename,
                read=source.read,
                project_id=TEST_PROJECT_ID,
                owner_id=TEST_USER_ID,
            )

    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        asyncio.run(upload(directory))
        assert list(directory.iterdir()) == []


def test_upload_file_is_removed_when_outer_transaction_rolls_back() -> None:
    class DeferredCleanupDocumentRepository(InMemoryDocumentRepository):
        rollback_callback = None

        def defer_file_cleanup(self, *, after_commit=None, after_rollback=None) -> None:
            self.rollback_callback = after_rollback

    async def upload(
        directory: Path, documents: DeferredCleanupDocumentRepository
    ) -> None:
        service = DocumentIngestionService(
            Settings(upload_dir=directory),
            InMemoryProjectRepository(),
            documents,
            delete_vectors=Mock(),
        )
        source = UploadFile(file=BytesIO(b"valid text"), filename="document.txt")
        await service.ingest(
            filename=source.filename,
            read=source.read,
            project_id=TEST_PROJECT_ID,
            owner_id=TEST_USER_ID,
        )

    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        documents = DeferredCleanupDocumentRepository()
        asyncio.run(upload(directory, documents))
        stored_path = directory / next(iter(documents.documents))

        assert stored_path.is_file()
        assert documents.rollback_callback is not None
        documents.rollback_callback()
        assert not stored_path.exists()


def test_upload_rejects_empty_invalid_and_unsupported_files_without_saving() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            cases = [
                ("empty.txt", b"", 422, "invalid_file"),
                ("bad.txt", b"\xff", 422, "invalid_file"),
                ("mismatch.pdf", b"plain text", 422, "invalid_file"),
                ("payload.exe", b"hello", 415, "unsupported_file_type"),
            ]
            for filename, content, status, code in cases:
                response = client.post(
                    "/api/v1/documents/upload",
                    data={"project_id": str(TEST_PROJECT_ID)},
                    files={"file": (filename, content, "application/octet-stream")},
                )
                assert response.status_code == status
                body = response.json()
                assert set(body) == {"success", "message", "data", "error"}
                assert body["success"] is False
                assert body["error"] == {"code": code}

        assert list(directory.iterdir()) == []


def test_process_rejects_malformed_pdf_and_leaves_original_available() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory) as client:
            upload_response = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={
                    "file": ("broken.pdf", b"%PDF-1.7 not a pdf", "application/pdf")
                },
            )
            upload_data = upload_response.json()["data"]
            stored_filename = stored_filename_for_document(upload_data["document_id"])
            process_response = client.post(
                f"/api/v1/documents/{upload_data['document_id']}/process"
            )

        assert upload_response.status_code == 201
        assert process_response.status_code == 202
        assert step_result(process_response)["status"] == "failed"
        assert step_result(process_response)["error_code"] == "invalid_file"
        assert (directory / stored_filename).exists()
        assert len(list(directory.iterdir())) == 1


def test_process_rejects_path_traversal_filename() -> None:
    with pytest.raises(AppError) as error:
        DocumentProcessingService._validate_stored_filename(
            "00000000-0000-0000-0000-000000000000_../outside.txt"
        )

    assert error.value.code == ErrorCode.VALIDATION_ERROR


def test_process_rejects_non_uuid_document_id() -> None:
    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir)) as client:
            response = client.post("/api/v1/documents/not-a-uuid/process")

        assert response.status_code == 422
        assert response.json()["error"] == {"code": "validation_error"}


def test_process_returns_not_found_for_unknown_id() -> None:
    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir)) as client:
            response = client.post(
                "/api/v1/documents/00000000-0000-0000-0000-000000000000/process"
            )

        assert response.status_code == 404
        assert response.json()["error"] == {"code": "not_found"}


def test_upload_enforces_configured_size_limit() -> None:
    with TemporaryDirectory() as temporary_dir:
        directory = Path(temporary_dir)
        with client_for(directory, max_size=10) as client:
            response = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("large.txt", b"01234567890", "text/plain")},
            )
        assert response.status_code == 413
        body = response.json()
        assert set(body) == {"success", "message", "data", "error"}
        assert body["success"] is False
        assert body["error"] == {"code": "file_too_large"}
        assert list(directory.iterdir()) == []


def teardown_function() -> None:
    app.dependency_overrides.clear()
    for attribute in ("test_document_repository", "test_processing_repository"):
        if hasattr(app.state, attribute):
            delattr(app.state, attribute)


def test_the_worker_task_processes_one_document_or_the_whole_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.modules.documents import tasks
    from app.modules.jobs.public import JobWork

    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir)) as client:
            ids = [
                client.post(
                    "/api/v1/documents/upload",
                    data={"project_id": str(TEST_PROJECT_ID)},
                    files={"file": (name, b"worker text", "text/plain")},
                ).json()["data"]["document_id"]
                for name in ("one.txt", "two.txt")
            ]
            service = app.dependency_overrides[get_document_processing_service]()
        monkeypatch.setattr(
            tasks, "get_document_processing_service", lambda *_: service
        )
        session = Mock(commit=AsyncMock())

        def run(options: dict) -> dict:
            work = JobWork(TEST_PROJECT_ID, TEST_USER_ID, options)
            return asyncio.run(tasks._process_documents(session, Mock(), work))

        one = run({"mode": "pending", "document_id": ids[0]})
        runs_after_one = len(app.state.test_processing_repository.runs)
        everything = run({"mode": "pending"})

    assert (one["document_id"], one["status"]) == (ids[0], "processed")
    assert runs_after_one == 1
    assert (everything["processed_count"], everything["skipped_count"]) == (1, 1)


def test_nul_characters_are_removed_from_extracted_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.modules.documents.services import processing

    page = LoadedDocument(page_content="re\x00fund", metadata={"title": "a\x00b"})
    monkeypatch.setitem(processing.DOCUMENT_LOADERS, ".pdf", lambda path: [page])

    (loaded,) = processing.DocumentLoader().load(Path("x.pdf"), ".pdf", "id", "x.pdf")

    assert loaded.page_content == "refund"
    assert loaded.metadata["title"] == "ab"


def test_a_long_arabic_filename_can_be_uploaded_and_deleted() -> None:
    name = "\u0645\u0644\u0641" * 60 + ".txt"
    assert len(sanitize_filename(name).encode()) <= 154
    assert sanitize_filename(name).endswith(".txt")

    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir)) as client:
            upload = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": (name, b"text", "text/plain")},
            )
            document_id = upload.json()["data"]["document_id"]
            deleted = client.delete(f"/api/v1/documents/{document_id}")
        remaining = list(Path(temporary_dir).iterdir())

    assert upload.status_code == 201
    assert deleted.status_code == 200
    assert remaining == []


def test_upload_checks_the_extension_of_the_stored_name() -> None:
    with TemporaryDirectory() as temporary_dir:
        with client_for(Path(temporary_dir)) as client:
            response = client.post(
                "/api/v1/documents/upload",
                data={"project_id": str(TEST_PROJECT_ID)},
                files={"file": ("report.txt/", b"text", "text/plain")},
            )
        assert response.status_code == 415
        assert list(Path(temporary_dir).iterdir()) == []


def test_unexpected_errors_never_return_a_traceback() -> None:
    assert app.debug is False


def test_the_loaders_keep_the_text_and_the_page_details(tmp_path: Path) -> None:
    pdf = tmp_path / "a.pdf"
    writer = PdfWriter(clone_from=BytesIO(make_text_pdf()))
    writer.add_blank_page(width=100, height=100)
    writer.add_metadata(
        {"/Title": " Prices ", "/CreationDate": "D:20260102030405+02'00'"}
    )
    writer.write(pdf)
    text = tmp_path / "a.txt"
    text.write_bytes(b"\xef\xbb\xbfhello\r\nworld")
    load = processing.DocumentLoader().load

    first, second = load(pdf, ".pdf", "id", "a.pdf")
    (loaded,) = load(text, ".txt", "id", "a.txt")

    assert (first.page_content, second.page_content) == ("Hello PDF", "")
    assert (first.metadata["page"], second.metadata["page"]) == (0, 1)
    assert first.metadata["page_label"] == "1"
    assert first.metadata["total_pages"] == 2
    assert first.metadata["title"] == "Prices"
    assert first.metadata["creationdate"] == "2026-01-02T03:04:05+02:00"
    assert loaded.page_content == "hello\nworld"
