"""Keep only the current successful processing result per document."""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_latest_processing_result"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "processing_runs",
        sa.Column("source_hash", sa.String(length=64), nullable=True),
    )

    # Keep the newest successful result, if one exists. Failed/in-progress rows
    # and older successful runs are removed; their chunks cascade with the run.
    op.execute(
        sa.text(
            """
            WITH ranked_runs AS (
                SELECT id, status,
                       ROW_NUMBER() OVER (
                           PARTITION BY document_id
                           ORDER BY CASE WHEN status = 'completed' THEN 0 ELSE 1 END,
                                    created_at DESC, id DESC
                       ) AS run_number
                FROM processing_runs
            )
            DELETE FROM processing_runs AS runs
            USING ranked_runs
            WHERE runs.id = ranked_runs.id
              AND (ranked_runs.run_number > 1 OR ranked_runs.status <> 'completed')
            """
        )
    )

    op.drop_constraint("ck_processing_runs_status", "processing_runs", type_="check")
    op.create_check_constraint(
        "ck_processing_runs_status",
        "processing_runs",
        "status = 'completed'",
    )
    op.drop_index("ix_processing_runs_status", table_name="processing_runs")
    op.drop_index("ix_processing_runs_document_id", table_name="processing_runs")
    op.create_unique_constraint(
        "uq_processing_runs_document_id",
        "processing_runs",
        ["document_id"],
        deferrable=True,
        initially="DEFERRED",
    )


def downgrade() -> None:
    op.drop_constraint(
        "uq_processing_runs_document_id", "processing_runs", type_="unique"
    )
    op.drop_constraint("ck_processing_runs_status", "processing_runs", type_="check")
    op.create_check_constraint(
        "ck_processing_runs_status",
        "processing_runs",
        "status IN ('pending', 'processing', 'completed', 'failed')",
    )
    op.create_index(
        "ix_processing_runs_document_id",
        "processing_runs",
        ["document_id"],
        unique=False,
    )
    op.create_index(
        "ix_processing_runs_status", "processing_runs", ["status"], unique=False
    )
    op.drop_column("processing_runs", "source_hash")
