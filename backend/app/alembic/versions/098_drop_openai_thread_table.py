"""drop openai_thread

Revision ID: 098
Revises: 097
Create Date: 2026-12-04 00:00:00.000000

The Threads module was removed, so nothing reads or writes this table any more.
Rows are lost on upgrade; downgrade restores the schema as it stood at 097 (an
empty table) so older code can boot, not the data.
"""

import sqlalchemy as sa
from alembic import op

revision = "098"
down_revision = "097"
branch_labels = None
depends_on = None


def upgrade():
    op.drop_table("openai_thread")


def downgrade():
    op.create_table(
        "openai_thread",
        sa.Column(
            "id",
            sa.Integer(),
            nullable=False,
            comment="Unique identifier for the thread record",
        ),
        sa.Column(
            "thread_id",
            sa.String(),
            nullable=False,
            comment="OpenAI thread identifier",
        ),
        sa.Column(
            "prompt",
            sa.String(),
            nullable=False,
            comment="User prompt sent to the thread",
        ),
        sa.Column(
            "response",
            sa.String(),
            nullable=True,
            comment="Response received from OpenAI",
        ),
        sa.Column(
            "status",
            sa.String(),
            nullable=True,
            comment="Current status of the thread interaction",
        ),
        sa.Column(
            "error",
            sa.String(),
            nullable=True,
            comment="Error message if the interaction failed",
        ),
        sa.Column(
            "inserted_at",
            sa.DateTime(),
            nullable=False,
            comment="Timestamp when the record was created",
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            nullable=False,
            comment="Timestamp when the record was last updated",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_openai_thread_thread_id", "openai_thread", ["thread_id"], unique=True
    )
