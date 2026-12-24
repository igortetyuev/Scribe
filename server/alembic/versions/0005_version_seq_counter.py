"""Add a monotonic version sequence counter.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

VERSION_SEQ_COLUMN = sa.Column(
    "next_version_seq",
    sa.Integer(),
    nullable=False,
    server_default=sa.text("0"),
)


def upgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("documents") as batch_op:
            batch_op.add_column(VERSION_SEQ_COLUMN)
    else:
        op.add_column("documents", VERSION_SEQ_COLUMN)
    op.execute(
        sa.text(
            "UPDATE documents SET next_version_seq = COALESCE(("
            "SELECT MAX(versions.seq) FROM versions "
            "WHERE versions.document_id = documents.id"
            "), 0)"
        )
    )


def downgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("documents") as batch_op:
            batch_op.drop_column("next_version_seq")
    else:
        op.drop_column("documents", "next_version_seq")
