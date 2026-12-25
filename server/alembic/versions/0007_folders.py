"""Add folders table and documents.folder_id.

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-24

Migration 0007 is additive: it creates the empty ``folders`` table and adds a
nullable indexed ``documents.folder_id`` FK with ``ON DELETE SET NULL``. It
never backfills folder organization for existing documents. Downgrading drops
only folder organization (column and table); documents are never deleted.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ID_TYPE = sa.BigInteger().with_variant(sa.Integer(), "sqlite")
PARENT_ID_FK = "fk_folders_parent_id_folders"
FOLDER_ID_FK = "fk_documents_folder_id_folders"
FOLDER_ID_INDEX = "ix_documents_folder_id"


def upgrade() -> None:
    op.create_table(
        "folders",
        sa.Column("id", ID_TYPE, primary_key=True, autoincrement=True),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column(
            "parent_id",
            ID_TYPE,
            sa.ForeignKey("folders.id", name=PARENT_ID_FK, ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    if op.get_bind().dialect.name == "sqlite":
        # SQLite batch mode does not reflect FK constraints, so the column and
        # its FK are added in one recreate pass, then the index separately.
        with op.batch_alter_table("documents", recreate="always") as batch_op:
            batch_op.add_column(sa.Column("folder_id", ID_TYPE, nullable=True))
            batch_op.create_foreign_key(
                FOLDER_ID_FK,
                "folders",
                ["folder_id"],
                ["id"],
                ondelete="SET NULL",
            )
        with op.batch_alter_table("documents") as batch_op:
            batch_op.create_index(FOLDER_ID_INDEX, ["folder_id"])
    else:
        op.add_column("documents", sa.Column("folder_id", ID_TYPE, nullable=True))
        op.create_foreign_key(
            FOLDER_ID_FK,
            "documents",
            "folders",
            ["folder_id"],
            ["id"],
            ondelete="SET NULL",
        )
        op.create_index(FOLDER_ID_INDEX, "documents", ["folder_id"])


def downgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("documents", recreate="always") as batch_op:
            batch_op.drop_index(FOLDER_ID_INDEX)
            batch_op.drop_constraint(FOLDER_ID_FK, type_="foreignkey")
            batch_op.drop_column("folder_id")
    else:
        op.drop_index(FOLDER_ID_INDEX, table_name="documents")
        op.drop_constraint(FOLDER_ID_FK, "documents", type_="foreignkey")
        op.drop_column("documents", "folder_id")
    op.drop_table("folders")