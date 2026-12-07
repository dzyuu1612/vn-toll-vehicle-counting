"""Step 9 security migration: widen `cameras.stream_uri` to `Text` for Fernet ciphertext.

Revision ID: 0002_step9_security
Revises: 0001_initial_vn_toll
Create Date: 2026-12-07 11:45:00
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002_step9_security"
down_revision = "0001_initial_vn_toll"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("cameras") as batch_op:
        batch_op.alter_column(
            "stream_uri",
            existing_type=sa.String(length=512),
            type_=sa.Text(),
            existing_nullable=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("cameras") as batch_op:
        batch_op.alter_column(
            "stream_uri",
            existing_type=sa.Text(),
            type_=sa.String(length=512),
            existing_nullable=False,
        )
