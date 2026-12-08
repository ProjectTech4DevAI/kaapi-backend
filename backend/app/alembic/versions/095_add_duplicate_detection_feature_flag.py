"""add DUPLICATE_DETECTION feature flag key

Revision ID: 095
Revises: 094
Create Date: 2026-12-06 00:00:00.000000

Duplicate detection is gated per project, so only projects with this flag enabled can call it.
Postgres cannot drop an enum value, so downgrade rebuilds the type without it after deleting its rows.
"""

from alembic import op

revision = "095"
down_revision = "094"
branch_labels = None
depends_on = None


def upgrade():
    # ADD VALUE cannot run inside the migration's transaction on all PG versions.
    with op.get_context().autocommit_block():
        op.execute(
            "ALTER TYPE featureflagkey ADD VALUE IF NOT EXISTS 'DUPLICATE_DETECTION'"
        )


def downgrade():
    op.execute("DELETE FROM feature_flag WHERE key = 'DUPLICATE_DETECTION'")
    op.execute("ALTER TYPE featureflagkey RENAME TO featureflagkey_old")
    op.execute("CREATE TYPE featureflagkey AS ENUM ('ASSESSMENT', 'CHATBOT')")
    op.execute(
        "ALTER TABLE feature_flag ALTER COLUMN key TYPE featureflagkey "
        "USING key::text::featureflagkey"
    )
    op.execute("DROP TYPE featureflagkey_old")
