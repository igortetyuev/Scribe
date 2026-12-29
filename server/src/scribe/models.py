from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from scribe.db import Base, JSONBType, utcnow

ID_TYPE = BigInteger().with_variant(Integer, "sqlite")


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("username", name="uq_users_username"),
    )

    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), nullable=False)
    password_hash: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class AuthSession(Base):
    __tablename__ = "auth_sessions"
    __table_args__ = (
        UniqueConstraint("token_digest", name="uq_auth_sessions_token_digest"),
    )

    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "users.id",
            name="fk_auth_sessions_user_id_users",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )
    token_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class AuthLoginFailure(Base):
    __tablename__ = "auth_login_failures"
    __table_args__ = (
        Index("ix_auth_login_failures_ip_created_at", "ip", "created_at"),
        Index("ix_auth_login_failures_ip_username_created_at", "ip", "username", "created_at"),
        Index("ix_auth_login_failures_created_at", "created_at"),
    )

    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True, autoincrement=True)
    ip: Mapped[str] = mapped_column(String(45), nullable=False)
    username: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    pair_cleared_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True, autoincrement=True)
    title: Mapped[str | None] = mapped_column(String(200), nullable=True)
    head_version_id: Mapped[int | None] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "versions.id",
            name="fk_documents_head_version_id_versions",
            use_alter=True,
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    next_seq: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    next_version_seq: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    folder_id: Mapped[int | None] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "folders.id",
            name="fk_documents_folder_id_folders",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )
    owner_id: Mapped[int | None] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "users.id",
            name="fk_documents_owner_id_users",
            ondelete="RESTRICT",
        ),
        nullable=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class Folder(Base):
    __tablename__ = "folders"
    __table_args__ = (
        CheckConstraint("kind IN ('user', 'shared')", name="ck_folders_kind"),
        Index(
            "uq_folders_shared_root_per_user",
            "owner_id",
            unique=True,
            postgresql_where=text("kind = 'shared' AND parent_id IS NULL"),
            sqlite_where=text("kind = 'shared' AND parent_id IS NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    kind: Mapped[str] = mapped_column(
        String(10), nullable=False, default="user", server_default="user"
    )
    parent_id: Mapped[int | None] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "folders.id",
            name="fk_folders_parent_id_folders",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    owner_id: Mapped[int | None] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "users.id",
            name="fk_folders_owner_id_users",
            ondelete="RESTRICT",
        ),
        nullable=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class DocumentShare(Base):
    __tablename__ = "document_shares"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "recipient_user_id",
            name="uq_document_shares_document_recipient",
        ),
        CheckConstraint(
            "permission IN ('view', 'edit')", name="ck_document_shares_permission"
        ),
        CheckConstraint(
            "status IN ('pending', 'accepted', 'declined')",
            name="ck_document_shares_status",
        ),
    )

    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "documents.id",
            name="fk_document_shares_document_id_documents",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    recipient_user_id: Mapped[int] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "users.id",
            name="fk_document_shares_recipient_user_id_users",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    permission: Mapped[str] = mapped_column(String(10), nullable=False)
    status: Mapped[str] = mapped_column(String(10), nullable=False)
    folder_id: Mapped[int | None] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "folders.id",
            name="fk_document_shares_folder_id_folders",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class DocumentShareBlock(Base):
    __tablename__ = "document_share_blocks"
    __table_args__ = (
        UniqueConstraint(
            "blocker_user_id",
            "sender_user_id",
            name="uq_document_share_blocks_blocker_sender",
        ),
    )

    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True, autoincrement=True)
    blocker_user_id: Mapped[int] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "users.id",
            name="fk_document_share_blocks_blocker_user_id_users",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    sender_user_id: Mapped[int] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "users.id",
            name="fk_document_share_blocks_sender_user_id_users",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Utterance(Base):
    __tablename__ = "utterances"
    __table_args__ = (
        UniqueConstraint("document_id", "seq", name="uq_utterances_document_id_seq"),
        CheckConstraint(
            "kind IN ('speech', 'manual', 'import', 'restore', 'proofread', "
            "'reprocess', 'manual_trigger')",
            name="ck_utterances_kind",
        ),
        CheckConstraint(
            "status IN ('collecting', 'pending', 'processing', 'applied', 'noop', 'failed')",
            name="ck_utterances_status",
        ),
    )

    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "documents.id",
            name="fk_utterances_document_id_documents",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    understanding: Mapped[str | None] = mapped_column(Text, nullable=True)
    reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    llm_attempts: Mapped[Any] = mapped_column(JSONBType, nullable=True)
    version_id: Mapped[int | None] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "versions.id",
            name="fk_utterances_version_id_versions",
            use_alter=True,
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    source_utterance_id: Mapped[int | None] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "utterances.id",
            name="fk_utterances_source_utterance_id_utterances",
            ondelete="SET NULL",
        ),
        index=True,
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Version(Base):
    __tablename__ = "versions"
    __table_args__ = (
        UniqueConstraint("document_id", "seq", name="uq_versions_document_id_seq"),
        UniqueConstraint("utterance_id", name="uq_versions_utterance_id"),
    )

    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "documents.id",
            name="fk_versions_document_id_documents",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_id: Mapped[int | None] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "versions.id",
            name="fk_versions_parent_id_versions",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    utterance_id: Mapped[int | None] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "utterances.id",
            name="fk_versions_utterance_id_utterances",
            ondelete="SET NULL",
        ),
        nullable=True,
    )
    origin_utterance_id: Mapped[int | None] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "utterances.id",
            name="fk_versions_origin_utterance_id_utterances",
            use_alter=True,
            ondelete="SET NULL",
        ),
        index=True,
        nullable=True,
    )
    content: Mapped[Any] = mapped_column(JSONBType, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class Edit(Base):
    __tablename__ = "edits"

    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True, autoincrement=True)
    version_id: Mapped[int] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "versions.id",
            name="fk_edits_version_id_versions",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    utterance_id: Mapped[int] = mapped_column(
        ID_TYPE,
        ForeignKey(
            "utterances.id",
            name="fk_edits_utterance_id_utterances",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    ord: Mapped[int] = mapped_column(Integer, nullable=False)
    op: Mapped[Any] = mapped_column(JSONBType, nullable=False)


class AppSetting(Base):
    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value: Mapped[Any] = mapped_column(JSONBType, nullable=False)


class SemanticIndexState(Base):
    __tablename__ = "semantic_index_state"
    __table_args__ = (
        CheckConstraint(
            "dirty_seq >= 0 AND indexed_seq >= 0 AND cleanup_seq >= 0",
            name="ck_semantic_index_state_seq_nonnegative",
        ),
        CheckConstraint(
            "indexed_seq <= dirty_seq AND cleanup_seq <= dirty_seq",
            name="ck_semantic_index_state_seq_order",
        ),
        CheckConstraint(
            "attempts >= 0",
            name="ck_semantic_index_state_attempts_nonnegative",
        ),
    )

    document_id: Mapped[int] = mapped_column(
        ID_TYPE, primary_key=True, autoincrement=False
    )
    dirty_seq: Mapped[int] = mapped_column(
        ID_TYPE, nullable=False, default=0, server_default=text("0")
    )
    indexed_seq: Mapped[int] = mapped_column(
        ID_TYPE, nullable=False, default=0, server_default=text("0")
    )
    cleanup_seq: Mapped[int] = mapped_column(
        ID_TYPE, nullable=False, default=0, server_default=text("0")
    )
    first_dirty_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_dirty_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    next_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    last_error_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_success_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    claim_token: Mapped[str | None] = mapped_column(String(36), nullable=True)
    claim_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )
