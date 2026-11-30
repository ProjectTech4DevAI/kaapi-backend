"""deactivate OpenAI models with announced shutdowns

Revision ID: 094
Revises: 093
Create Date: 2026-11-30 00:00:00.000000

OpenAI has shut down gpt-4.1-nano (Oct 23, 2026) and announced shutdowns for the rest
(Dec 11, 2026 to Apr 1, 2027): https://developers.openai.com/api/docs/deprecations
Rows are deactivated, not deleted, so existing configs and llm_call history keep resolving.
"""

from alembic import op

revision = "094"
down_revision = "093"
branch_labels = None
depends_on = None

DEPRECATED_OPENAI_MODELS = (
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-5.1",
    "gpt-5.4-nano",
)


def _set_active(is_active: bool) -> None:
    names = ", ".join(f"'{name}'" for name in DEPRECATED_OPENAI_MODELS)
    op.execute(
        f"""
        UPDATE global.model_config
        SET is_active = {str(is_active).upper()}, updated_at = NOW()
        WHERE provider = 'openai' AND model_name IN ({names})
        """
    )


def upgrade():
    _set_active(False)


def downgrade():
    _set_active(True)
