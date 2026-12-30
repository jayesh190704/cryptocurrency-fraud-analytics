"""add model_version to fraud predictions

Revision ID: 9a31c6f4d2e8
Revises: c7d1e4f6a902
Create Date: 2026-12-17 23:22:00

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "9a31c6f4d2e8"
down_revision = "c7d1e4f6a902"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "fraud_predictions",
        sa.Column("model_version", sa.String(length=40), nullable=True),
    )


def downgrade():
    op.drop_column("fraud_predictions", "model_version")
