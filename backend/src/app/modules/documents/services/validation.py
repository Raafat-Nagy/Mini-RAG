import codecs
from abc import ABC, abstractmethod
from pathlib import Path

from app.modules.documents.exceptions import InvalidFileError, UnsupportedFileTypeError

VALIDATION_CHUNK_SIZE = 64 * 1024


class BaseFileValidator(ABC):
    @abstractmethod
    def validate(self, path: Path) -> None:
        """Raise an application error when file content does not match its type."""


class PDFValidator(BaseFileValidator):
    def validate(self, path: Path) -> None:
        with path.open("rb") as source:
            header = source.read(1024)
        if not header.startswith(b"%PDF-"):
            raise InvalidFileError(
                "The file has a .pdf extension but does not contain a valid PDF header."
            )


class TXTValidator(BaseFileValidator):
    def validate(self, path: Path) -> None:
        with path.open("rb") as source:
            if source.read(5).startswith(b"%PDF-"):
                raise InvalidFileError(
                    "The file contains a PDF signature but uses a .txt extension."
                )
            source.seek(0)

            decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
            try:
                while chunk := source.read(VALIDATION_CHUNK_SIZE):
                    if b"\x00" in chunk:
                        raise InvalidFileError(
                            "The .txt file contains binary data and is not valid "
                            "UTF-8 text."
                        )
                    decoded = decoder.decode(chunk)
                    if any(
                        ord(char) < 32 and char not in "\t\n\r\f" for char in decoded
                    ):
                        raise InvalidFileError(
                            "The .txt file contains unsupported control characters."
                        )
                decoder.decode(b"", final=True)
            except UnicodeDecodeError as exc:
                raise InvalidFileError(
                    "The .txt file must be valid UTF-8 text."
                ) from exc


VALIDATORS: dict[str, type[BaseFileValidator]] = {
    ".pdf": PDFValidator,
    ".txt": TXTValidator,
}


class FileValidator:
    def validate_extension(self, filename: str | None) -> str:
        extension = Path(filename or "").suffix.lower()
        if extension not in VALIDATORS:
            raise UnsupportedFileTypeError(tuple(VALIDATORS))
        return extension

    def validate(self, path: Path, extension: str) -> None:
        validator_class = VALIDATORS.get(extension)
        if validator_class is None:
            raise UnsupportedFileTypeError(tuple(VALIDATORS))
        validator_class().validate(path)
