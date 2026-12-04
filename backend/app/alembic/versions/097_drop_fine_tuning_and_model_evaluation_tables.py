"""drop fine_tuning and model_evaluation

Revision ID: 097
Revises: 096
Create Date: 2026-12-04 00:00:00.000000

The Fine-tuning and Model evaluation modules were removed, so nothing reads or
writes these tables any more. Rows are lost on upgrade; downgrade restores the schema
as it stood at 096 (empty tables) so older code can boot, not the data.

model_evaluation references fine_tuning, so it is dropped first and recreated last.
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "097"
down_revision = "096"
branch_labels = None
depends_on = None


def upgrade():
    op.drop_table("model_evaluation")
    op.drop_table("fine_tuning")
    op.execute("DROP TYPE IF EXISTS modelevaluationstatus")
    op.execute("DROP TYPE IF EXISTS finetuningstatus")


def downgrade():
    lifecycle_status = ("pending", "running", "completed", "failed")
    finetuning_status = postgresql.ENUM(*lifecycle_status, name="finetuningstatus")
    modelevaluation_status = postgresql.ENUM(
        *lifecycle_status, name="modelevaluationstatus"
    )

    op.create_table(
        "fine_tuning",
        sa.Column(
            "base_model",
            sa.String(),
            nullable=False,
            comment="Base model used for fine-tuning",
        ),
        sa.Column(
            "split_ratio",
            sa.Float(),
            nullable=False,
            comment="Train/test split ratio for the dataset",
        ),
        sa.Column(
            "document_id",
            sa.Uuid(),
            nullable=False,
            comment="Reference to the training document",
        ),
        sa.Column(
            "training_file_id",
            sa.String(),
            nullable=True,
            comment="OpenAI training file identifier",
        ),
        sa.Column(
            "system_prompt",
            sa.Text(),
            nullable=False,
            comment="System prompt used during fine-tuning",
        ),
        sa.Column(
            "id",
            sa.Integer(),
            nullable=False,
            comment="Unique identifier for the fine-tuning job",
        ),
        sa.Column(
            "provider_job_id",
            sa.String(),
            nullable=True,
            comment="Fine-tuning job ID returned by the provider",
        ),
        sa.Column(
            "status",
            finetuning_status,
            server_default="pending",
            nullable=False,
            comment="Current status of the fine-tuning job",
        ),
        sa.Column(
            "fine_tuned_model",
            sa.String(),
            nullable=True,
            comment="Name of the resulting fine-tuned model",
        ),
        sa.Column(
            "train_data_s3_object",
            sa.String(),
            nullable=True,
            comment="S3 URL of the training data",
        ),
        sa.Column(
            "test_data_s3_object",
            sa.String(),
            nullable=True,
            comment="S3 URL of the testing data",
        ),
        sa.Column(
            "error_message",
            sa.String(),
            nullable=True,
            comment="Error message if the job failed",
        ),
        sa.Column(
            "project_id",
            sa.Integer(),
            nullable=False,
            comment="Reference to the project",
        ),
        sa.Column(
            "organization_id",
            sa.Integer(),
            nullable=False,
            comment="Reference to the organization",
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
            "deleted_at",
            sa.DateTime(),
            nullable=True,
            comment="Timestamp when the job was deleted",
        ),
        sa.ForeignKeyConstraint(["document_id"], ["document.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["organization_id"], ["organization.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["project_id"], ["project.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_fine_tuning_project_id", "fine_tuning", ["project_id"])
    op.create_index(
        "ix_fine_tuning_document_project", "fine_tuning", ["document_id", "project_id"]
    )

    op.create_table(
        "model_evaluation",
        sa.Column(
            "fine_tuning_id",
            sa.Integer(),
            nullable=False,
            comment="Reference to the fine-tuning job",
        ),
        sa.Column(
            "id",
            sa.Integer(),
            nullable=False,
            comment="Unique identifier for the model evaluation",
        ),
        sa.Column(
            "document_id",
            sa.Uuid(),
            nullable=False,
            comment="Reference to the evaluation document",
        ),
        sa.Column(
            "fine_tuned_model",
            sa.String(),
            nullable=False,
            comment="Name of the fine-tuned model being evaluated",
        ),
        sa.Column(
            "test_data_s3_object",
            sa.String(),
            nullable=False,
            comment="S3 URI of the testing data",
        ),
        sa.Column(
            "base_model",
            sa.String(),
            nullable=False,
            comment="Base model used for fine-tuning",
        ),
        sa.Column(
            "split_ratio",
            sa.Float(),
            nullable=False,
            comment="Train/test split ratio used",
        ),
        sa.Column(
            "system_prompt",
            sa.Text(),
            nullable=False,
            comment="System prompt used during evaluation",
        ),
        sa.Column(
            "score",
            sa.JSON(),
            nullable=True,
            comment="Evaluation scores per metric (e.g., MCC)",
        ),
        sa.Column(
            "prediction_data_s3_object",
            sa.String(),
            nullable=True,
            comment="S3 URL where the prediction data is stored",
        ),
        sa.Column(
            "status",
            modelevaluation_status,
            server_default="pending",
            nullable=False,
            comment="Current status of the evaluation",
        ),
        sa.Column(
            "error_message",
            sa.String(),
            nullable=True,
            comment="Error message if evaluation failed",
        ),
        sa.Column(
            "project_id",
            sa.Integer(),
            nullable=False,
            comment="Reference to the project",
        ),
        sa.Column(
            "organization_id",
            sa.Integer(),
            nullable=False,
            comment="Reference to the organization",
        ),
        sa.Column(
            "inserted_at",
            sa.DateTime(),
            nullable=False,
            comment="Timestamp when the evaluation was created",
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            nullable=False,
            comment="Timestamp when the evaluation was last updated",
        ),
        sa.Column(
            "deleted_at",
            sa.DateTime(),
            nullable=True,
            comment="Timestamp when the evaluation was deleted",
        ),
        sa.ForeignKeyConstraint(["document_id"], ["document.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["fine_tuning_id"], ["fine_tuning.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"], ["organization.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["project_id"], ["project.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_model_evaluation_project_id", "model_evaluation", ["project_id"]
    )
    op.create_index(
        "ix_model_evaluation_fine_tuning_project",
        "model_evaluation",
        ["fine_tuning_id", "project_id"],
    )
    op.create_index(
        "ix_model_evaluation_document_project_updated_at",
        "model_evaluation",
        ["document_id", "project_id", sa.text("updated_at DESC")],
        postgresql_where=sa.text("deleted_at IS NULL"),
    )
