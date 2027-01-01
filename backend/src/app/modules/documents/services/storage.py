import re
import unicodedata
import uuid
from pathlib import Path
from uuid import UUID

from app.exceptions.infrastructure import FileStorageError
from app.modules.documents.repositories.document import DocumentRepository

MAX_STEM_BYTES = 150


def sanitize_filename(filename: str | None) -> str:
    """Keep a readable basename while removing path components and unsafe chars."""
    raw_name = (filename or "document").replace("\\", "/").split("/")[-1]
    suffix = Path(raw_name).suffix
    stem = raw_name[: -len(suffix)] if suffix else raw_name
    stem = unicodedata.normalize("NFKC", stem)
    stem = re.sub(r"[^\w .-]", "_", stem, flags=re.UNICODE)
    stem = re.sub(r"\s+", "_", stem).strip(" ._-") or "document"
    # Bound the user-controlled part while leaving its extension intact. File names
    # are limited to 255 bytes, and a letter outside ASCII takes more than one.
    stem = stem.encode()[:MAX_STEM_BYTES].decode(errors="ignore")
    stem = stem.rstrip(" ._-") or "document"
    safe_suffix = suffix.lower() if re.fullmatch(r"\.[A-Za-z0-9]{1,10}", suffix) else ""
    return f"{stem}{safe_suffix}"


async def stage_project_files_for_deletion(
    documents: DocumentRepository, upload_dir: Path, project_id: UUID, owner_id: UUID
) -> None:
    for document in await documents.list_all_for_project_for_owner(
        project_id, owner_id
    ):
        stage_source_file_for_deletion(documents, upload_dir, document.storage_key)


def stage_source_file_for_deletion(
    documents: DocumentRepository, upload_dir: Path, storage_key: str
) -> None:
    storage_dir = upload_dir.expanduser().resolve()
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

    documents.defer_file_cleanup(
        after_commit=remove_staged_file,
        after_rollback=restore_staged_file,
    )
