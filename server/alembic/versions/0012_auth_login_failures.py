"""Add auth_login_failures table for durable throttling.

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-28

Migration 0012 creates the auth_login_failures table with composite indexes
for pair and IP-wide throttle queries. Downgrading drops only this table.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "auth_login_failures",
        sa.Column(
            "id",
            sa.BigInteger().with_variant(sa.Integer, "sqlite"),
            primary_key=True,
            autoincrement=True,
        ),
        sa.Column("ip", sa.String(45), nullable=False),
        sa.Column("username", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("pair_cleared_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_auth_login_failures_ip_created_at",
        "auth_login_failures",
        ["ip", "created_at"],
    )
    op.create_index(
        "ix_auth_login_failures_ip_username_created_at",
        "auth_login_failures",
        ["ip", "username", "created_at"],
    )
    op.create_index(
        "ix_auth_login_failures_created_at",
        "auth_login_failures",
        ["created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_auth_login_failures_created_at", table_name="auth_login_failures")
    op.drop_index("ix_auth_login_failures_ip_username_created_at", table_name="auth_login_failures")
    op.drop_index("ix_auth_login_failures_ip_created_at", table_name="auth_login_failures")
    op.drop_table("auth_login_failures")