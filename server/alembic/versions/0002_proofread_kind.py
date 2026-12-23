"""Add proofread utterance kind.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-23
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_KIND_CHECK = "kind IN ('speech', 'manual', 'import', 'restore')"
NEW_KIND_CHECK = "kind IN ('speech', 'manual', 'import', 'restore', 'proofread')"
STATUS_CHECK = (
    "status IN ('collecting', 'pending', 'processing', 'applied', 'noop', 'failed')"
)


def _convert_proofread_rows() -> None:
    """Non-destructive downgrade conversion; never deletes rows."""
    op.execute(
        sa.text(
            "UPDATE utterances SET status = 'failed', "
            "error_code = 'proofread_unsupported', "
            "error_detail = 'proofread_unsupported' "
            "WHERE kind = 'proofread' "
            "AND status IN ('pending', 'processing', 'collecting')"
        )
    )
    op.execute(
        sa.text("UPDATE utterances SET kind = 'manual' WHERE kind = 'proofread'")
    )


def upgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        # SQLite batch mode does not reflect CHECK constraints, so both the
        # kind and status constraints are explicitly dropped and recreated.
        with op.batch_alter_table("utterances", recreate="always") as batch_op:
            batch_op.drop_constraint("ck_utterances_kind", type_="check")
            batch_op.drop_constraint("ck_utterances_status", type_="check")
            batch_op.create_check_constraint("ck_utterances_kind", NEW_KIND_CHECK)
            batch_op.create_check_constraint("ck_utterances_status", STATUS_CHECK)
    else:
        op.drop_constraint("ck_utterances_kind", "utterances", type_="check")
        op.create_check_constraint(
            "ck_utterances_kind", "utterances", NEW_KIND_CHECK
        )


def downgrade() -> None:
    _convert_proofread_rows()
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("utterances", recreate="always") as batch_op:
            batch_op.drop_constraint("ck_utterances_kind", type_="check")
            batch_op.drop_constraint("ck_utterances_status", type_="check")
            batch_op.create_check_constraint("ck_utterances_kind", OLD_KIND_CHECK)
            batch_op.create_check_constraint("ck_utterances_status", STATUS_CHECK)
    else:
        op.drop_constraint("ck_utterances_kind", "utterances", type_="check")
        op.create_check_constraint(
            "ck_utterances_kind", "utterances", OLD_KIND_CHECK
        )