"""Initial Scribe schema.

Revision ID: 0001
Revises:
Create Date: 2026-12-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ID_TYPE = sa.BigInteger().with_variant(sa.Integer(), "sqlite")
JSON_TYPE = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "documents",
        sa.Column("id", ID_TYPE, primary_key=True, autoincrement=True, nullable=False),
        sa.Column("title", sa.String(length=200), nullable=True),
        sa.Column("head_version_id", ID_TYPE, nullable=True),
        sa.Column("next_seq", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "utterances",
        sa.Column("id", ID_TYPE, primary_key=True, autoincrement=True, nullable=False),
        sa.Column("document_id", ID_TYPE, nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("understanding", sa.Text(), nullable=True),
        sa.Column("reasoning", sa.Text(), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_detail", sa.Text(), nullable=True),
        sa.Column("llm_attempts", JSON_TYPE, nullable=True),
        sa.Column("version_id", ID_TYPE, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name="fk_utterances_document_id_documents",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("document_id", "seq", name="uq_utterances_document_id_seq"),
        sa.CheckConstraint(
            "kind IN ('speech', 'manual', 'import', 'restore')",
            name="ck_utterances_kind",
        ),
        sa.CheckConstraint(
            "status IN ('collecting', 'pending', 'processing', 'applied', 'noop', 'failed')",
            name="ck_utterances_status",
        ),
    )

    op.create_table(
        "versions",
        sa.Column("id", ID_TYPE, primary_key=True, autoincrement=True, nullable=False),
        sa.Column("document_id", ID_TYPE, nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("parent_id", ID_TYPE, nullable=True),
        sa.Column("utterance_id", ID_TYPE, nullable=True),
        sa.Column("content", JSON_TYPE, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name="fk_versions_document_id_documents",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["parent_id"],
            ["versions.id"],
            name="fk_versions_parent_id_versions",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["utterance_id"],
            ["utterances.id"],
            name="fk_versions_utterance_id_utterances",
            ondelete="SET NULL",
        ),
        sa.UniqueConstraint("document_id", "seq", name="uq_versions_document_id_seq"),
        sa.UniqueConstraint("utterance_id", name="uq_versions_utterance_id"),
    )

    op.create_table(
        "edits",
        sa.Column("id", ID_TYPE, primary_key=True, autoincrement=True, nullable=False),
        sa.Column("version_id", ID_TYPE, nullable=False),
        sa.Column("utterance_id", ID_TYPE, nullable=False),
        sa.Column("ord", sa.Integer(), nullable=False),
        sa.Column("op", JSON_TYPE, nullable=False),
        sa.ForeignKeyConstraint(
            ["version_id"],
            ["versions.id"],
            name="fk_edits_version_id_versions",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["utterance_id"],
            ["utterances.id"],
            name="fk_edits_utterance_id_utterances",
            ondelete="CASCADE",
        ),
    )

    op.create_table(
        "app_settings",
        sa.Column("key", sa.String(length=128), primary_key=True, nullable=False),
        sa.Column("value", JSON_TYPE, nullable=False),
    )

    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("documents") as batch_op:
            batch_op.create_foreign_key(
                "fk_documents_head_version_id_versions",
                "versions",
                ["head_version_id"],
                ["id"],
                ondelete="SET NULL",
            )
        with op.batch_alter_table("utterances") as batch_op:
            batch_op.create_foreign_key(
                "fk_utterances_version_id_versions",
                "versions",
                ["version_id"],
                ["id"],
                ondelete="SET NULL",
            )
    else:
        op.create_foreign_key(
            "fk_documents_head_version_id_versions",
            "documents",
            "versions",
            ["head_version_id"],
            ["id"],
            ondelete="SET NULL",
        )
        op.create_foreign_key(
            "fk_utterances_version_id_versions",
            "utterances",
            "versions",
            ["version_id"],
            ["id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table("utterances") as batch_op:
            batch_op.drop_constraint(
                "fk_utterances_version_id_versions", type_="foreignkey"
            )
        with op.batch_alter_table("documents") as batch_op:
            batch_op.drop_constraint(
                "fk_documents_head_version_id_versions", type_="foreignkey"
            )
    else:
        op.drop_constraint(
            "fk_utterances_version_id_versions", "utterances", type_="foreignkey"
        )
        op.drop_constraint(
            "fk_documents_head_version_id_versions", "documents", type_="foreignkey"
        )
    op.drop_table("app_settings")
    op.drop_table("edits")
    op.drop_table("versions")
    op.drop_table("utterances")
    op.drop_table("documents")
