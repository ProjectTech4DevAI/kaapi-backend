"""deactivate deprecated OpenAI models

Revision ID: 096
Revises: 095
Create Date: 2026-11-30 00:00:00.000000

OpenAI has shut down gpt-4.1-nano (Oct 23, 2026) and announced shutdowns for most of the
rest (Dec 11, 2026 to Apr 1, 2027): https://developers.openai.com/api/docs/deprecations
gpt-5.2 and the gpt-5.4 family are dropped from the exposed list in favour of newer models.
Rows are deactivated, not deleted, so existing configs and llm_call history keep resolving.
"""

from alembic import op

revision = "096"
down_revision = "095"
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
    "gpt-5.2",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-5.4-pro",
    "gpt-5.2-pro",
    "gpt-5.3-chat-latest",
    "o3-mini",
    "o3",
    "o4-mini",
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
