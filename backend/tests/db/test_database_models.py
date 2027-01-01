from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime
from sqlalchemy.dialects import postgresql

from app.db.base import Base
from app.modules.auth.models import User
from app.modules.documents.models import Chunk, Document, ProcessingRun
from app.modules.projects.models import Project
from app.modules.rag.models import EMBEDDING_DIMENSIONS, ChunkEmbedding


def test_models_register_expected_database_tables() -> None:
    assert set(Base.metadata.tables) == {
        "users",
        "projects",
        "documents",
        "processing_runs",
        "chunks",
        "chunk_embeddings",
        "jobs",
        "conversations",
        "exchanges",
    }


def test_all_database_datetime_columns_are_timezone_aware() -> None:
    datetime_columns = [
        column
        for table in Base.metadata.tables.values()
        for column in table.columns
        if isinstance(column.type, DateTime)
    ]

    assert datetime_columns
    assert all(column.type.timezone for column in datetime_columns)


def test_chunk_metadata_maps_to_postgres_jsonb_column() -> None:
    column = Chunk.__table__.c["metadata"]

    assert isinstance(column.type, postgresql.JSONB)
    assert not column.nullable


def test_project_and_chunk_uniqueness_constraints_exist() -> None:
    project_constraints = {
        constraint.name for constraint in Project.__table__.constraints
    }
    chunk_constraints = {constraint.name for constraint in Chunk.__table__.constraints}
    run_constraints = {
        constraint.name for constraint in ProcessingRun.__table__.constraints
    }

    assert "uq_projects_owner_name" in project_constraints
    assert "uq_chunks_run_index" in chunk_constraints
    assert "uq_processing_runs_document_id" in run_constraints
    run_constraint = next(
        constraint
        for constraint in ProcessingRun.__table__.constraints
        if constraint.name == "uq_processing_runs_document_id"
    )
    assert run_constraint.deferrable is True
    assert run_constraint.initially == "DEFERRED"
    assert ProcessingRun.__table__.c.source_hash.nullable


def test_foreign_key_relationships_are_cascading() -> None:
    assert User.projects.property.back_populates == "owner"
    assert Project.documents.property.back_populates == "project"
    assert Document.processing_run.property.back_populates == "document"
    assert not Document.processing_run.property.uselist
    assert ProcessingRun.chunks.property.back_populates == "processing_run"
    assert Chunk.processing_run.property.back_populates == "chunks"

    assert (
        next(iter(Document.__table__.c.project_id.foreign_keys)).ondelete == "CASCADE"
    )
    assert (
        next(iter(ProcessingRun.__table__.c.document_id.foreign_keys)).ondelete
        == "CASCADE"
    )
    assert next(iter(Chunk.__table__.c.processing_run_id.foreign_keys)).ondelete == (
        "CASCADE"
    )


def test_chunk_embeddings_store_fixed_width_vectors() -> None:
    column = ChunkEmbedding.__table__.c["embedding"]

    assert isinstance(column.type, Vector)
    assert column.type.dim == EMBEDDING_DIMENSIONS == 384
    assert not column.nullable


def test_chunk_embeddings_are_keyed_by_chunk_and_cascade() -> None:
    table = ChunkEmbedding.__table__

    assert [column.name for column in table.primary_key.columns] == ["chunk_id"]
    assert next(iter(table.c.chunk_id.foreign_keys)).ondelete == "CASCADE"
    assert next(iter(table.c.project_id.foreign_keys)).ondelete == "CASCADE"
    assert next(iter(table.c.project_id.foreign_keys)).column.table.name == "projects"


def test_chunk_embeddings_expose_the_vector_store_columns() -> None:
    table = ChunkEmbedding.__table__

    assert table.c.content.nullable is False
    assert isinstance(table.c.langchain_metadata.type, postgresql.JSONB)
    assert table.c.langchain_metadata.nullable
    assert isinstance(table.c.tsv.type, postgresql.TSVECTOR)
    assert table.c.tsv.nullable


def test_chunk_has_one_embedding_row() -> None:
    assert ChunkEmbedding.chunk.property.back_populates == "embedding"
    assert Chunk.embedding.property.back_populates == "chunk"
    assert Chunk.embedding.property.uselist is False
