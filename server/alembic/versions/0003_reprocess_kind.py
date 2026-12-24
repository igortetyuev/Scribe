"""Add reprocess utterance kind and versions.origin_utterance_id.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_KIND_CHECK = "kind IN ('speech', 'manual', 'import', 'restore', 'proofread')"
NEW_KIND_CHECK = (
    "kind IN ('speech', 'manual', 'import', 'restore', 'proofread', 'reprocess')"
)
STATUS_CHECK = (
    "status IN ('collecting', 'pending', 'processing', 'applied', 'noop', 'failed')"
)
ORIGIN_FK = "fk_versions_origin_utterance_id_utterances"
ORIGIN_INDEX = "ix_versions_origin_utterance_id"
ORIGIN_COLUMN = sa.Column(
    "origin_utterance_id",
    sa.BigInteger().with_variant(sa.Integer, "sqlite"),
    nullable=True,
)


def _convert_reprocess_rows() -> None:
    """Non-destructive downgrade conversion; never deletes rows."""
    op.execute(
        sa.text(
            "UPDATE utterances SET status = 'failed', "
            "error_code = 'reprocess_unsupported', "
            "error_detail = 'reprocess_unsupported' "
            "WHERE kind = 'reprocess' "
            "AND status IN ('pending', 'processing', 'collecting')"
        )
    )
    op.execute(
        sa.text("UPDATE utterances SET kind = 'manual' WHERE kind = 'reprocess'")
    )


def upgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        # SQLite batch mode does not reflect CHECK constraints, so both the
        # kind and status constraints are explicitly dropped and recreated.
        with op.batch_alter_table("versions", recreate="always") as batch_op:
            batch_op.add_column(ORIGIN_COLUMN)
            batch_op.create_foreign_key(
                ORIGIN_FK,
                "utterances",
                ["origin_utterance_id"],
                ["id"],
                ondelete="SET NULL",
            )
        with op.batch_alter_table("versions") as batch_op:
            batch_op.create_index(ORIGIN_INDEX, ["origin_utterance_id"])
        with op.batch_alter_table("utterances", recreate="always") as batch_op:
            batch_op.drop_constraint("ck_utterances_kind", type_="check")
            batch_op.drop_constraint("ck_utterances_status", type_="check")
            batch_op.create_check_constraint("ck_utterances_kind", NEW_KIND_CHECK)
            batch_op.create_check_constraint("ck_utterances_status", STATUS_CHECK)
    else:
        op.add_column("versions", ORIGIN_COLUMN)
        op.create_foreign_key(
            ORIGIN_FK,
            "versions",
            "utterances",
            ["origin_utterance_id"],
            ["id"],
            ondelete="SET NULL",
        )
        op.create_index(
            ORIGIN_INDEX, "versions", ["origin_utterance_id"]
        )
        op.drop_constraint("ck_utterances_kind", "utterances", type_="check")
        op.create_check_constraint(
            "ck_utterances_kind", "utterances", NEW_KIND_CHECK
        )


def downgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("versions", recreate="always") as batch_op:
            batch_op.drop_index(ORIGIN_INDEX)
            batch_op.drop_constraint(ORIGIN_FK, type_="foreignkey")
            batch_op.drop_column("origin_utterance_id")
    else:
        op.drop_index(ORIGIN_INDEX, table_name="versions")
        op.drop_constraint(ORIGIN_FK, "versions", type_="foreignkey")
        op.drop_column("versions", "origin_utterance_id")
    _convert_reprocess_rows()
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
