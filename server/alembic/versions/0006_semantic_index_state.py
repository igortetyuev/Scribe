"""Add durable semantic indexing state/outbox table.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-24

Migration 0006 is intentionally additive and creates an empty table. It never
scans or backfills existing documents into semantic indexing state.
Downgrading drops only semantic bookkeeping/tombstones, not user documents;
run it only while semantic indexing is disabled/stopped.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ID_TYPE = sa.BigInteger().with_variant(sa.Integer(), "sqlite")


def upgrade() -> None:
    op.create_table(
        "semantic_index_state",
        sa.Column(
            "document_id",
            ID_TYPE,
            primary_key=True,
            autoincrement=False,
            nullable=False,
        ),
        sa.Column(
            "dirty_seq",
            ID_TYPE,
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "indexed_seq",
            ID_TYPE,
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "cleanup_seq",
            ID_TYPE,
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "first_dirty_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "last_dirty_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "attempts",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "next_attempt_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column("last_error_code", sa.String(length=64), nullable=True),
        sa.Column(
            "last_error_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "last_success_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column("claim_token", sa.String(length=36), nullable=True),
        sa.Column(
            "claim_expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.CheckConstraint(
            "dirty_seq >= 0 AND indexed_seq >= 0 AND cleanup_seq >= 0",
            name="ck_semantic_index_state_seq_nonnegative",
        ),
        sa.CheckConstraint(
            "indexed_seq <= dirty_seq AND cleanup_seq <= dirty_seq",
            name="ck_semantic_index_state_seq_order",
        ),
        sa.CheckConstraint(
            "attempts >= 0",
            name="ck_semantic_index_state_attempts_nonnegative",
        ),
    )


def downgrade() -> None:
    op.drop_table("semantic_index_state")
