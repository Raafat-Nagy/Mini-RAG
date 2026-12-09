"""Store chunk embeddings in a pgvector table owned by the app."""

from collections.abc import Sequence

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0003_pgvector_embeddings"
down_revision: str | None = "0002_latest_processing_result"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Fixed here on purpose: a migration describes the schema it was written for,
# so the width is repeated instead of imported from the running application.
EMBEDDING_DIMENSIONS = 384


def upgrade() -> None:
    # The extension ships with the pgvector/pgvector image; a plain postgres
    # image fails here with: extension "vector" is not available.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "chunk_embeddings",
        sa.Column("chunk_id", sa.Uuid(), nullable=False),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSIONS), nullable=False),
        sa.Column("langchain_metadata", postgresql.JSONB(), nullable=True),
        sa.Column("tsv", postgresql.TSVECTOR(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["chunk_id"], ["chunks.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("chunk_id"),
    )
    op.create_index(
        "ix_chunk_embeddings_project_id", "chunk_embeddings", ["project_id"]
    )
    op.create_index(
        "ix_chunk_embeddings_embedding_hnsw",
        "chunk_embeddings",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index(
        "ix_chunk_embeddings_tsv",
        "chunk_embeddings",
        ["tsv"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("ix_chunk_embeddings_tsv", table_name="chunk_embeddings")
    op.drop_index(
        "ix_chunk_embeddings_embedding_hnsw",
        table_name="chunk_embeddings",
        postgresql_using="hnsw",
    )
    op.drop_index("ix_chunk_embeddings_project_id", table_name="chunk_embeddings")
    op.drop_table("chunk_embeddings")
    op.execute("DROP EXTENSION IF EXISTS vector")
