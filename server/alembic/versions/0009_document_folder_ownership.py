"""Add nullable owner_id columns to documents and folders.

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-25

Migration 0009 is additive: it adds nullable indexed ``owner_id`` FK columns
with ``ON DELETE RESTRICT`` to ``documents`` and ``folders``. It never creates
a bootstrap user, never backfills ownership, and never touches ``app_settings``.
Downgrading drops only the ownership columns; documents and folders are never
deleted.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ID_TYPE = sa.BigInteger().with_variant(sa.Integer(), "sqlite")
DOC_OWNER_ID_FK = "fk_documents_owner_id_users"
FOLDER_OWNER_ID_FK = "fk_folders_owner_id_users"
DOC_OWNER_ID_INDEX = "ix_documents_owner_id"
FOLDER_OWNER_ID_INDEX = "ix_folders_owner_id"


def upgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        # SQLite batch mode does not reflect FK constraints, so the column and
        # its FK are added in one recreate pass, then the index separately.
        with op.batch_alter_table("documents", recreate="always") as batch_op:
            batch_op.add_column(sa.Column("owner_id", ID_TYPE, nullable=True))
            batch_op.create_foreign_key(
                DOC_OWNER_ID_FK,
                "users",
                ["owner_id"],
                ["id"],
                ondelete="RESTRICT",
            )
        with op.batch_alter_table("documents") as batch_op:
            batch_op.create_index(DOC_OWNER_ID_INDEX, ["owner_id"])
        with op.batch_alter_table("folders", recreate="always") as batch_op:
            batch_op.add_column(sa.Column("owner_id", ID_TYPE, nullable=True))
            batch_op.create_foreign_key(
                FOLDER_OWNER_ID_FK,
                "users",
                ["owner_id"],
                ["id"],
                ondelete="RESTRICT",
            )
        with op.batch_alter_table("folders") as batch_op:
            batch_op.create_index(FOLDER_OWNER_ID_INDEX, ["owner_id"])
    else:
        op.add_column("documents", sa.Column("owner_id", ID_TYPE, nullable=True))
        op.create_foreign_key(
            DOC_OWNER_ID_FK,
            "documents",
            "users",
            ["owner_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        op.create_index(DOC_OWNER_ID_INDEX, "documents", ["owner_id"])
        op.add_column("folders", sa.Column("owner_id", ID_TYPE, nullable=True))
        op.create_foreign_key(
            FOLDER_OWNER_ID_FK,
            "folders",
            "users",
            ["owner_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        op.create_index(FOLDER_OWNER_ID_INDEX, "folders", ["owner_id"])


def downgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("documents", recreate="always") as batch_op:
            batch_op.drop_index(DOC_OWNER_ID_INDEX)
            batch_op.drop_constraint(DOC_OWNER_ID_FK, type_="foreignkey")
            batch_op.drop_column("owner_id")
        with op.batch_alter_table("folders", recreate="always") as batch_op:
            batch_op.drop_index(FOLDER_OWNER_ID_INDEX)
            batch_op.drop_constraint(FOLDER_OWNER_ID_FK, type_="foreignkey")
            batch_op.drop_column("owner_id")
    else:
        op.drop_index(DOC_OWNER_ID_INDEX, table_name="documents")
        op.drop_constraint(DOC_OWNER_ID_FK, "documents", type_="foreignkey")
        op.drop_column("documents", "owner_id")
        op.drop_index(FOLDER_OWNER_ID_INDEX, table_name="folders")
        op.drop_constraint(FOLDER_OWNER_ID_FK, "folders", type_="foreignkey")
        op.drop_column("folders", "owner_id")