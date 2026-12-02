"""add decision completion type

Revision ID: 094
Revises: 093
Create Date: 2026-11-29 00:00:00.000000

Decision calls (POST /decision/call) need a config tag, a job type, a webhook
resource type and a model_config completion type. ADD VALUE must commit before a
later statement can use the new value, so the enum changes run in an autocommit
block first.

Postgres cannot drop an enum value, so downgrade only reverts the model_config
rows; the four enum values stay, as in earlier enum migrations.

Both Decision models carry their price under a "decision" pricing key;
gpt-6-luna keeps its text pricing next to it. Decision calls bill input
tokens only.
The gemini-decision-1 upsert fills pricing only when it is empty, so a price
changed later survives a re-run.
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

    op.execute(
        """
        UPDATE global.model_config
        SET completion_type = array_append(
                completion_type, 'decision'::global.completion_type_enum
            ),
            pricing = COALESCE(pricing, '{}'::jsonb)
                || '{"decision": {"input_token_cost": 0.1, "output_token_cost": 0}}'::jsonb,
            updated_at = NOW()
        WHERE provider = 'openai'
          AND model_name = 'gpt-6-luna'
          AND NOT ('decision'::global.completion_type_enum = ANY(completion_type))
        """
    )

    op.execute(
        """
        INSERT INTO global.model_config
            (provider, model_name, completion_type, config, input_modalities,
             output_modalities, pricing, is_active, inserted_at, updated_at)
        VALUES
            ('google-aistudio', 'gemini-decision-1',
             ARRAY['decision']::global.completion_type_enum[],
             '{}',
             '{TEXT,IMAGE}', '{TEXT}',
             '{"decision": {"input_token_cost": 0.1, "output_token_cost": 0}}',
             true, NOW(), NOW())
        ON CONFLICT (provider, model_name) DO UPDATE SET
            completion_type = EXCLUDED.completion_type,
            pricing         = COALESCE(global.model_config.pricing, EXCLUDED.pricing),
            updated_at      = NOW()
        """
    )


def downgrade():
    op.execute(
        """
        UPDATE global.model_config
        SET completion_type = array_remove(
                completion_type, 'decision'::global.completion_type_enum
            ),
            pricing = pricing - 'decision',
            updated_at = NOW()
        WHERE provider = 'openai' AND model_name = 'gpt-6-luna'
        """
    )
    op.execute(
        "DELETE FROM global.model_config "
        "WHERE provider = 'google-aistudio' AND model_name = 'gemini-decision-1'"
    )
