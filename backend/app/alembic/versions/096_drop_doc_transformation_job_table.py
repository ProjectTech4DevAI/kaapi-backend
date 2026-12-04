"""drop doc_transformation_job

Revision ID: 096
Revises: 095
Create Date: 2026-12-04 00:00:00.000000

The Document transformation module was removed, so nothing reads or writes this
table any more. Rows are lost on upgrade; downgrade restores the schema as it stood
at 095 (an empty table) so older code can boot, not the data.

document.source_document_id is kept: transformed documents that already exist are
still ordinary documents and remain listable.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "096"
down_revision = "095"
branch_labels = None
depends_on = None


def upgrade():
    op.drop_table("doc_transformation_job")
    op.execute("DROP TYPE IF EXISTS transformationstatus")


def downgrade():
    transformation_status = postgresql.ENUM(
        "PENDING", "PROCESSING", "COMPLETED", "FAILED", name="transformationstatus"
    )

    op.create_table(
        "doc_transformation_job",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
            comment="Unique identifier for the transformation job",
        ),
        sa.Column(
            "source_document_id",
            sa.Uuid(),
            nullable=False,
            comment="Reference to the source document being transformed",
        ),
        sa.Column(
            "transformed_document_id",
            sa.Uuid(),
            nullable=True,
            comment="Reference to the resulting transformed document",
        ),
        sa.Column(
            "status",
            transformation_status,
            nullable=False,
            comment="Current status (PENDING, PROCESSING, COMPLETED, FAILED)",
        ),
        sa.Column(
            "error_message",
            sa.String(),
            nullable=True,
            comment="Error message if transformation failed",
        ),
        sa.Column(
            "inserted_at",
            sa.DateTime(),
            nullable=False,
            comment="Timestamp when the job was created",
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            nullable=False,
            comment="Timestamp when the job was last updated",
        ),
        sa.Column(
            "task_id",
            sa.String(),
            nullable=True,
            comment="Celery task ID for async processing",
        ),
        sa.Column(
            "trace_id",
            sa.String(),
            nullable=True,
            comment="Tracing ID for correlating logs and traces",
        ),
        sa.ForeignKeyConstraint(
            ["source_document_id"], ["document.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["transformed_document_id"], ["document.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_doc_transformation_job_source_document_id",
        "doc_transformation_job",
        ["source_document_id"],
    )
    op.create_index(
        "ix_doc_transformation_job_transformed_document_id",
        "doc_transformation_job",
        ["transformed_document_id"],
    )
    op.create_index(
        "ix_doc_transformation_job_status_inserted_at",
        "doc_transformation_job",
        ["status", "inserted_at"],
    )
