from collections.abc import Iterator
from contextlib import contextmanager

from openai import APIConnectionError

from app.exceptions.common import AppError, ErrorCode, TemporaryError


class QdrantNotConfiguredError(AppError):
    code = ErrorCode.INTERNAL_ERROR
    default_message = "The qdrant vector store backend needs QDRANT_URL."


class EmbeddingsUnreachableError(TemporaryError):
    code = ErrorCode.AI_UNAVAILABLE
    default_message = (
        "The embeddings server is not reachable. Check that it is running."
    )


class VectorStoreUnreachableError(TemporaryError):
    code = ErrorCode.VECTOR_STORE_UNAVAILABLE
    default_message = "The Qdrant server is not reachable. Check that it is running."


class ChunkTooLongError(AppError):
    code = ErrorCode.PROCESSING_ERROR
    default_message = (
        "Some chunks are too long for the embeddings model. Process the files again "
        "with a smaller chunk size."
    )


@contextmanager
def reports_embeddings() -> Iterator[None]:
    """Name the stopped server, so a failed job or answer can say what to check."""
    try:
        yield
    except APIConnectionError as error:
        raise EmbeddingsUnreachableError() from error
