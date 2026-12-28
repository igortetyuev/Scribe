"""Add sharing schema: folder kind, document shares, share blocks.

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-26

Migration 0010 adds ``folders.kind`` ('user'/'shared'; existing rows backfill
to 'user'), a partial unique index enforcing at most one shared root per user,
the ``document_shares`` and ``document_share_blocks`` tables, and backfills one
«Общие» shared root per existing user without reclassifying or renaming
unrelated folders. Downgrading drops the sharing tables, the shared roots and
their subtrees, and the ``kind`` column; documents are never deleted.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ID_TYPE = sa.BigInteger().with_variant(sa.Integer(), "sqlite")
SHARED_ROOT_INDEX = "uq_folders_shared_root_per_user"
SHARED_ROOT_WHERE = "kind = 'shared' AND parent_id IS NULL"
SHARED_SUBTREE_CTE = (
    "WITH RECURSIVE shared_subtree AS ("
    "SELECT id FROM folders WHERE kind = 'shared' "
    "UNION ALL "
    "SELECT f.id FROM folders f JOIN shared_subtree s ON f.parent_id = s.id"
    ") "
)


def upgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        # SQLite batch mode does not reflect check constraints, so the column
        # and its constraint are added in one recreate pass.
        with op.batch_alter_table("folders", recreate="always") as batch_op:
            batch_op.add_column(
                sa.Column(
                    "kind",
                    sa.String(length=10),
                    nullable=False,
                    server_default="user",
                )
            )
            batch_op.create_check_constraint(
                "ck_folders_kind", "kind IN ('user', 'shared')"
            )
    else:
        op.add_column(
            "folders",
            sa.Column(
                "kind",
                sa.String(length=10),
                nullable=False,
                server_default="user",
            ),
        )
        op.create_check_constraint(
            "ck_folders_kind", "folders", "kind IN ('user', 'shared')"
        )
    op.create_index(
        SHARED_ROOT_INDEX,
        "folders",
        ["owner_id"],
        unique=True,
        sqlite_where=sa.text(SHARED_ROOT_WHERE),
        postgresql_where=sa.text(SHARED_ROOT_WHERE),
    )
    op.create_table(
        "document_shares",
        sa.Column("id", ID_TYPE, primary_key=True, autoincrement=True),
        sa.Column(
            "document_id",
            ID_TYPE,
            sa.ForeignKey(
                "documents.id",
                name="fk_document_shares_document_id_documents",
                ondelete="CASCADE",
            ),
            nullable=False,
        ),
        sa.Column(
            "recipient_user_id",
            ID_TYPE,
            sa.ForeignKey(
                "users.id",
                name="fk_document_shares_recipient_user_id_users",
                ondelete="CASCADE",
            ),
            nullable=False,
        ),
        sa.Column("permission", sa.String(length=10), nullable=False),
        sa.Column("status", sa.String(length=10), nullable=False),
        sa.Column(
            "folder_id",
            ID_TYPE,
            sa.ForeignKey(
                "folders.id",
                name="fk_document_shares_folder_id_folders",
                ondelete="SET NULL",
            ),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "document_id",
            "recipient_user_id",
            name="uq_document_shares_document_recipient",
        ),
        sa.CheckConstraint(
            "permission IN ('view', 'edit')", name="ck_document_shares_permission"
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'accepted', 'declined')",
            name="ck_document_shares_status",
        ),
    )
    op.create_table(
        "document_share_blocks",
        sa.Column("id", ID_TYPE, primary_key=True, autoincrement=True),
        sa.Column(
            "blocker_user_id",
            ID_TYPE,
            sa.ForeignKey(
                "users.id",
                name="fk_document_share_blocks_blocker_user_id_users",
                ondelete="CASCADE",
            ),
            nullable=False,
        ),
        sa.Column(
            "sender_user_id",
            ID_TYPE,
            sa.ForeignKey(
                "users.id",
                name="fk_document_share_blocks_sender_user_id_users",
                ondelete="CASCADE",
            ),
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "blocker_user_id",
            "sender_user_id",
            name="uq_document_share_blocks_blocker_sender",
        ),
    )
    # Backfill exactly one shared root per existing user; the guard keeps the
    # backfill idempotent if it is ever rerun without a downgrade.
    op.execute(
        "INSERT INTO folders (name, parent_id, owner_id, kind, created_at, "
        "updated_at) "
        "SELECT 'Общие', NULL, u.id, 'shared', CURRENT_TIMESTAMP, "
        "CURRENT_TIMESTAMP FROM users u WHERE NOT EXISTS ("
        "SELECT 1 FROM folders f WHERE f.owner_id = u.id "
        "AND f.kind = 'shared' AND f.parent_id IS NULL)"
    )


def downgrade() -> None:
    # Drop sharing metadata: shared roots and their subtrees first, then the
    # sharing tables and the kind column. Documents are never deleted.
    op.execute(
        "UPDATE documents SET folder_id = NULL WHERE folder_id IN ("
        f"{SHARED_SUBTREE_CTE}"
        "SELECT id FROM shared_subtree)"
    )
    op.execute(
        "DELETE FROM folders WHERE id IN ("
        f"{SHARED_SUBTREE_CTE}"
        "SELECT id FROM shared_subtree)"
    )
    op.drop_index(SHARED_ROOT_INDEX, table_name="folders")
    op.drop_table("document_shares")
    op.drop_table("document_share_blocks")
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("folders", recreate="always") as batch_op:
            batch_op.drop_constraint("ck_folders_kind", type_="check")
            batch_op.drop_column("kind")
    else:
        op.drop_constraint("ck_folders_kind", "folders", type_="check")
        op.drop_column("folders", "kind")