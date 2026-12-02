"""add decision completion type

Revision ID: 094
Revises: 093
Create Date: 2026-11-29 00:00:00.000000

Decision API: adds DECISION to config_tag, jobtype and webhookresourcetypeenum, and decision to completion_type_enum.
"""

from alembic import op

revision = "094"
down_revision = "093"
branch_labels = None
depends_on = None


def upgrade():
    with op.get_context().autocommit_block():
        op.execute("ALTER TYPE config_tag ADD VALUE IF NOT EXISTS 'DECISION'")
        op.execute("ALTER TYPE jobtype ADD VALUE IF NOT EXISTS 'DECISION'")
        op.execute(
            "ALTER TYPE webhookresourcetypeenum ADD VALUE IF NOT EXISTS 'DECISION'"
        )
        op.execute(
            "ALTER TYPE global.completion_type_enum ADD VALUE IF NOT EXISTS 'decision'"
        )


def downgrade():
    # Postgres cannot drop an enum value.
    pass
