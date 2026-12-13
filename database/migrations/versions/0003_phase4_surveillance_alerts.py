"""Phase 4 surveillance & alerts migration: AlertRule table, CrossingEvent snapshot/ocr_tag, ModelRun inference_backend.

Revision ID: 0003_phase4_surveillance_alerts
Revises: 0002_step9_security
Create Date: 2026-12-13 07:20:00
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003_phase4_surveillance_alerts"
down_revision = "0002_step9_security"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "model_runs",
        sa.Column(
            "inference_backend",
            sa.String(length=32),
            nullable=False,
            server_default="auto",
        ),
    )
    op.add_column(
        "crossing_events",
        sa.Column("snapshot_path", sa.String(length=512), nullable=True),
    )
    op.add_column(
        "crossing_events",
        sa.Column("ocr_tag", sa.String(length=32), nullable=True),
    )

    op.create_table(
        "alert_rules",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("camera_id", sa.String(length=36), nullable=True),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("popup_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("sound_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("filter_classes_json", sa.JSON(), nullable=False),
        sa.Column("filter_directions_json", sa.JSON(), nullable=False),
        sa.Column("telegram_enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("telegram_bot_token", sa.Text(), nullable=True),
        sa.Column("telegram_chat_id", sa.String(length=128), nullable=True),
        sa.Column("webhook_enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("webhook_url", sa.Text(), nullable=True),
        sa.Column(
            "snapshot_retention_days",
            sa.Integer(),
            nullable=False,
            server_default="7",
        ),
        sa.Column("cooldown_s", sa.Float(), nullable=False, server_default="2.0"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["camera_id"], ["cameras.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_alert_rules_camera_id", "alert_rules", ["camera_id"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_alert_rules_camera_id", table_name="alert_rules")
    op.drop_table("alert_rules")

    with op.batch_alter_table("crossing_events") as batch_op:
        batch_op.drop_column("ocr_tag")
        batch_op.drop_column("snapshot_path")

    with op.batch_alter_table("model_runs") as batch_op:
        batch_op.drop_column("inference_backend")
