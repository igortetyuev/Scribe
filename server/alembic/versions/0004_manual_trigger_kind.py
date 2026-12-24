"""Add manual-trigger utterances and their source link.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_KIND_CHECK = (
    "kind IN ('speech', 'manual', 'import', 'restore', 'proofread', 'reprocess')"
)
NEW_KIND_CHECK = (
    "kind IN ('speech', 'manual', 'import', 'restore', 'proofread', "
    "'reprocess', 'manual_trigger')"
)
STATUS_CHECK = (
    "status IN ('collecting', 'pending', 'processing', 'applied', 'noop', 'failed')"
)
SOURCE_FK = "fk_utterances_source_utterance_id_utterances"
SOURCE_INDEX = "ix_utterances_source_utterance_id"
SOURCE_COLUMN = sa.Column(
    "source_utterance_id",
    sa.BigInteger().with_variant(sa.Integer, "sqlite"),
    nullable=True,
)


def _convert_manual_trigger_rows() -> None:
    """Non-destructive downgrade conversion; never deletes rows."""
    op.execute(
        sa.text(
            "UPDATE utterances SET status = 'failed', "
            "error_code = 'manual_trigger_unsupported', "
            "error_detail = 'manual_trigger_unsupported' "
            "WHERE kind = 'manual_trigger' "
            "AND status IN ('pending', 'processing', 'collecting')"
        )
    )
    op.execute(
        sa.text(
            "UPDATE utterances SET kind = 'manual' "
            "WHERE kind = 'manual_trigger'"
        )
    )


def upgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        # SQLite batch mode does not reflect CHECK constraints, so both the
        # kind and status constraints are explicitly dropped and recreated.
        with op.batch_alter_table("utterances", recreate="always") as batch_op:
            batch_op.add_column(SOURCE_COLUMN)
            batch_op.create_foreign_key(
                SOURCE_FK,
                "utterances",
                ["source_utterance_id"],
                ["id"],
                ondelete="SET NULL",
            )
            batch_op.drop_constraint("ck_utterances_kind", type_="check")
            batch_op.drop_constraint("ck_utterances_status", type_="check")
            batch_op.create_check_constraint("ck_utterances_kind", NEW_KIND_CHECK)
            batch_op.create_check_constraint("ck_utterances_status", STATUS_CHECK)
        with op.batch_alter_table("utterances") as batch_op:
            batch_op.create_index(SOURCE_INDEX, ["source_utterance_id"])
    else:
        op.add_column("utterances", SOURCE_COLUMN)
        op.create_foreign_key(
            SOURCE_FK,
            "utterances",
            "utterances",
            ["source_utterance_id"],
            ["id"],
            ondelete="SET NULL",
        )
        op.create_index(
            SOURCE_INDEX, "utterances", ["source_utterance_id"]
        )
        op.drop_constraint("ck_utterances_kind", "utterances", type_="check")
        op.create_check_constraint(
            "ck_utterances_kind", "utterances", NEW_KIND_CHECK
        )


def downgrade() -> None:
    _convert_manual_trigger_rows()
    if op.get_bind().dialect.name == "sqlite":
        op.drop_index(SOURCE_INDEX, table_name="utterances")
        with op.batch_alter_table("utterances", recreate="always") as batch_op:
            batch_op.drop_constraint(SOURCE_FK, type_="foreignkey")
            batch_op.drop_column("source_utterance_id")
            batch_op.drop_constraint("ck_utterances_kind", type_="check")
            batch_op.drop_constraint("ck_utterances_status", type_="check")
            batch_op.create_check_constraint("ck_utterances_kind", OLD_KIND_CHECK)
            batch_op.create_check_constraint("ck_utterances_status", STATUS_CHECK)
    else:
        op.drop_index(SOURCE_INDEX, table_name="utterances")
        op.drop_constraint(SOURCE_FK, "utterances", type_="foreignkey")
        op.drop_column("utterances", "source_utterance_id")
        op.drop_constraint("ck_utterances_kind", "utterances", type_="check")
        op.create_check_constraint(
            "ck_utterances_kind", "utterances", OLD_KIND_CHECK
        )
