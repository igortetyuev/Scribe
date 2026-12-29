"""Add last_seen_at to auth_sessions for idle timeout tracking.

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-28

Migration 0011 is additive: it adds the ``last_seen_at`` column to
``auth_sessions`` and backfills it from ``created_at`` for pre-existing rows.
Downgrading drops only the security metadata column.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Add column as nullable first, then backfill, then make non-nullable.
    op.add_column(
        "auth_sessions",
        sa.Column(
            "last_seen_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )
    # Backfill from created_at for pre-existing rows.
    op.execute("UPDATE auth_sessions SET last_seen_at = created_at")
    # Make column non-nullable.
    op.alter_column("auth_sessions", "last_seen_at", nullable=False)


def downgrade() -> None:
    op.drop_column("auth_sessions", "last_seen_at")