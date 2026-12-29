"""Default-suite migration tests executing real Alembic paths on scratch SQLite DBs."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

SERVER_DIR = Path(__file__).resolve().parents[1]


def _run_alembic(url: str, *args: str) -> None:
    env = os.environ.copy()
    env["SCRIBE_DATABASE_URL"] = url
    result = subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=SERVER_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"alembic {' '.join(args)} failed with exit code {result.returncode}:\n"
            f"{result.stdout}\n{result.stderr}"
        )


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "migrations.db"


@pytest.fixture
def db_url(db_path: Path) -> str:
    return f"sqlite+aiosqlite:///{db_path}"


def _connect(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(db_path)


def _insert_utterance(db_path: Path, *, seq: int, kind: str, status: str) -> None:
    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT OR IGNORE INTO documents "
            "(id, title, next_seq, created_at, updated_at) "
            "VALUES (1, 'migration-test', 0, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO utterances (document_id, seq, kind, status, text, created_at) "
            "VALUES (1, ?, ?, ?, '', '2026-01-01T00:00:00Z')",
            (seq, kind, status),
        )
        conn.commit()
    finally:
        conn.close()


def test_upgrade_head_accepts_proofread_and_rejects_bogus_kind_and_status(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "head")

    _insert_utterance(db_path, seq=1, kind="proofread", status="pending")

    with pytest.raises(sqlite3.IntegrityError):
        _insert_utterance(db_path, seq=2, kind="bogus", status="pending")
    with pytest.raises(sqlite3.IntegrityError):
        _insert_utterance(db_path, seq=3, kind="speech", status="bogus")


def test_downgrade_converts_proofread_rows_and_reupgrade_accepts(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "head")

    # Unfinished proofread rows plus terminal-status boundary rows.
    _insert_utterance(db_path, seq=1, kind="proofread", status="pending")
    _insert_utterance(db_path, seq=2, kind="proofread", status="processing")
    _insert_utterance(db_path, seq=3, kind="proofread", status="collecting")
    _insert_utterance(db_path, seq=4, kind="proofread", status="applied")
    _insert_utterance(db_path, seq=5, kind="proofread", status="failed")
    _insert_utterance(db_path, seq=6, kind="proofread", status="noop")

    _run_alembic(db_url, "downgrade", "0001")

    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT seq, kind, status, error_code FROM utterances ORDER BY seq"
        ).fetchall()
    finally:
        conn.close()
    # No rows deleted; every proofread row became manual.
    assert [row[0] for row in rows] == [1, 2, 3, 4, 5, 6]
    assert all(row[1] == "manual" for row in rows)
    # Unfinished rows are failed with stable proofread_unsupported details.
    assert [(row[2], row[3]) for row in rows[:3]] == [
        ("failed", "proofread_unsupported")
    ] * 3
    # Terminal statuses are preserved without corruption.
    assert [row[2] for row in rows[3:]] == ["applied", "failed", "noop"]
    assert all(row[3] is None for row in rows[3:])

    with pytest.raises(sqlite3.IntegrityError):
        _insert_utterance(db_path, seq=7, kind="proofread", status="pending")

    _run_alembic(db_url, "upgrade", "head")
    _insert_utterance(db_path, seq=7, kind="proofread", status="pending")


def _version_columns(db_path: Path) -> list[str]:
    conn = _connect(db_path)
    try:
        return [row[1] for row in conn.execute("PRAGMA table_info(versions)")]
    finally:
        conn.close()


def test_0003_upgrade_accepts_reprocess_and_rejects_bogus(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "head")

    assert "origin_utterance_id" in _version_columns(db_path)
    _insert_utterance(db_path, seq=1, kind="reprocess", status="pending")

    with pytest.raises(sqlite3.IntegrityError):
        _insert_utterance(db_path, seq=2, kind="bogus", status="pending")
    with pytest.raises(sqlite3.IntegrityError):
        _insert_utterance(db_path, seq=3, kind="reprocess", status="bogus")


def test_0003_downgrade_converts_reprocess_rows_and_reupgrade(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "head")

    _insert_utterance(db_path, seq=1, kind="reprocess", status="pending")
    _insert_utterance(db_path, seq=2, kind="reprocess", status="processing")
    _insert_utterance(db_path, seq=3, kind="reprocess", status="collecting")
    _insert_utterance(db_path, seq=4, kind="reprocess", status="applied")
    _insert_utterance(db_path, seq=5, kind="reprocess", status="failed")
    _insert_utterance(db_path, seq=6, kind="reprocess", status="noop")
    _insert_utterance(db_path, seq=7, kind="proofread", status="pending")

    _run_alembic(db_url, "downgrade", "0002")

    assert "origin_utterance_id" not in _version_columns(db_path)
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT seq, kind, status, error_code FROM utterances ORDER BY seq"
        ).fetchall()
    finally:
        conn.close()
    # No rows deleted; every reprocess row became manual, proofread kept.
    assert [row[0] for row in rows] == [1, 2, 3, 4, 5, 6, 7]
    assert [row[1] for row in rows] == ["manual"] * 6 + ["proofread"]
    # Unfinished rows are failed with stable reprocess_unsupported details.
    assert [(row[2], row[3]) for row in rows[:3]] == [
        ("failed", "reprocess_unsupported")
    ] * 3
    # Terminal statuses are preserved without corruption.
    assert [row[2] for row in rows[3:6]] == ["applied", "failed", "noop"]
    assert all(row[3] is None for row in rows[3:6])
    # The unfinished proofread row is untouched by the 0003 downgrade.
    assert rows[6][2] == "pending"
    assert rows[6][3] is None

    with pytest.raises(sqlite3.IntegrityError):
        _insert_utterance(db_path, seq=8, kind="reprocess", status="pending")

    _run_alembic(db_url, "upgrade", "head")
    _insert_utterance(db_path, seq=8, kind="reprocess", status="pending")


def _utterance_columns(db_path: Path) -> list[str]:
    conn = _connect(db_path)
    try:
        return [row[1] for row in conn.execute("PRAGMA table_info(utterances)")]
    finally:
        conn.close()


def test_0004_upgrade_accepts_manual_trigger_and_source_link(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "head")

    assert "source_utterance_id" in _utterance_columns(db_path)
    _insert_utterance(db_path, seq=1, kind="manual", status="applied")
    _insert_utterance(db_path, seq=2, kind="manual_trigger", status="pending")
    conn = _connect(db_path)
    try:
        conn.execute(
            "UPDATE utterances SET source_utterance_id = "
            "(SELECT id FROM utterances WHERE seq = 1) WHERE seq = 2"
        )
        conn.commit()
        source_id = conn.execute(
            "SELECT source_utterance_id FROM utterances WHERE seq = 2"
        ).fetchone()[0]
    finally:
        conn.close()
    assert source_id is not None

    with pytest.raises(sqlite3.IntegrityError):
        _insert_utterance(db_path, seq=3, kind="bogus", status="pending")
    with pytest.raises(sqlite3.IntegrityError):
        _insert_utterance(db_path, seq=4, kind="manual_trigger", status="bogus")


def test_0004_downgrade_converts_manual_trigger_rows_and_reupgrade(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "head")

    _insert_utterance(db_path, seq=1, kind="manual_trigger", status="pending")
    _insert_utterance(db_path, seq=2, kind="manual_trigger", status="processing")
    _insert_utterance(db_path, seq=3, kind="manual_trigger", status="collecting")
    _insert_utterance(db_path, seq=4, kind="manual_trigger", status="applied")
    _insert_utterance(db_path, seq=5, kind="manual_trigger", status="failed")
    _insert_utterance(db_path, seq=6, kind="manual_trigger", status="noop")
    _insert_utterance(db_path, seq=7, kind="speech", status="pending")

    _run_alembic(db_url, "downgrade", "0003")

    assert "source_utterance_id" not in _utterance_columns(db_path)
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT seq, kind, status, error_code FROM utterances ORDER BY seq"
        ).fetchall()
    finally:
        conn.close()
    assert [row[0] for row in rows] == [1, 2, 3, 4, 5, 6, 7]
    assert [row[1] for row in rows] == ["manual"] * 6 + ["speech"]
    assert [(row[2], row[3]) for row in rows[:3]] == [
        ("failed", "manual_trigger_unsupported")
    ] * 3
    assert [row[2] for row in rows[3:6]] == ["applied", "failed", "noop"]
    assert all(row[3] is None for row in rows[3:6])
    assert rows[6][2] == "pending"
    assert rows[6][3] is None

    with pytest.raises(sqlite3.IntegrityError):
        _insert_utterance(db_path, seq=8, kind="manual_trigger", status="pending")

    _run_alembic(db_url, "upgrade", "head")
    _insert_utterance(db_path, seq=8, kind="manual_trigger", status="pending")


def test_0005_backfills_version_counter_and_downgrade_removes_it(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "0004")

    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO documents "
            "(id, title, next_seq, created_at, updated_at) "
            "VALUES (1, 'migration-test', 0, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO versions "
            "(id, document_id, seq, parent_id, utterance_id, content, created_at) "
            "VALUES (10, 1, 0, NULL, NULL, '{}', '2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO versions "
            "(id, document_id, seq, parent_id, utterance_id, content, created_at) "
            "VALUES (11, 1, 2, 10, NULL, '{}', '2026-01-01T00:01:00Z')"
        )
        conn.commit()
    finally:
        conn.close()

    _run_alembic(db_url, "upgrade", "head")

    conn = _connect(db_path)
    try:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(documents)")]
        counter = conn.execute(
            "SELECT next_version_seq FROM documents WHERE id = 1"
        ).fetchone()[0]
    finally:
        conn.close()
    assert "next_version_seq" in columns
    assert counter == 2

    _run_alembic(db_url, "downgrade", "0004")
    conn = _connect(db_path)
    try:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(documents)")]
    finally:
        conn.close()
    assert "next_version_seq" not in columns


def test_0006_creates_empty_state_table_with_constraints_and_downgrade(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "0005")

    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO documents "
            "(id, title, next_seq, next_version_seq, created_at, updated_at) "
            "VALUES (1, 'pre-existing', 0, 0, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        conn.commit()
    finally:
        conn.close()

    _run_alembic(db_url, "upgrade", "head")

    conn = _connect(db_path)
    try:
        columns = {
            row[1]: row for row in conn.execute("PRAGMA table_info(semantic_index_state)")
        }
        assert {
            "document_id",
            "dirty_seq",
            "indexed_seq",
            "cleanup_seq",
            "first_dirty_at",
            "last_dirty_at",
            "attempts",
            "next_attempt_at",
            "last_error_code",
            "last_error_at",
            "last_success_at",
            "claim_token",
            "claim_expires_at",
            "created_at",
            "updated_at",
        } <= set(columns)
        # Migration 0006 must never backfill existing documents.
        assert conn.execute(
            "SELECT COUNT(*) FROM semantic_index_state"
        ).fetchone()[0] == 0

        conn.execute(
            "INSERT INTO semantic_index_state "
            "(document_id, created_at, updated_at) "
            "VALUES (1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        row = conn.execute(
            "SELECT dirty_seq, indexed_seq, cleanup_seq, attempts "
            "FROM semantic_index_state WHERE document_id = 1"
        ).fetchone()
        assert tuple(row) == (0, 0, 0, 0)

        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO semantic_index_state "
                "(document_id, created_at, updated_at) "
                "VALUES (1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO semantic_index_state "
                "(document_id, dirty_seq, created_at, updated_at) "
                "VALUES (2, -1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO semantic_index_state "
                "(document_id, dirty_seq, indexed_seq, created_at, updated_at) "
                "VALUES (2, 0, 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO semantic_index_state "
                "(document_id, dirty_seq, cleanup_seq, created_at, updated_at) "
                "VALUES (2, 0, 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO semantic_index_state "
                "(document_id, attempts, created_at, updated_at) "
                "VALUES (2, -1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
        conn.rollback()
    finally:
        conn.close()

    _run_alembic(db_url, "downgrade", "0005")
    conn = _connect(db_path)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert "semantic_index_state" not in tables
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
    finally:
        conn.close()

    _run_alembic(db_url, "upgrade", "head")
    conn = _connect(db_path)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM semantic_index_state"
        ).fetchone()[0] == 0
    finally:
        conn.close()


def test_0010_sharing_schema_backfill_and_downgrade(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "0009")

    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO users (id, username, created_at, updated_at) "
            "VALUES (1, 'alice', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO users (id, username, created_at, updated_at) "
            "VALUES (2, 'bob', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO users (id, username, created_at, updated_at) "
            "VALUES (3, 'carol', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        # Pre-existing ordinary folder named «Общие» must stay kind='user'.
        conn.execute(
            "INSERT INTO folders (id, name, parent_id, owner_id, created_at, "
            "updated_at) VALUES (10, 'Общие', NULL, 1, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO folders (id, name, parent_id, owner_id, created_at, "
            "updated_at) VALUES (11, 'root', NULL, 2, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO documents (id, title, next_seq, next_version_seq, "
            "owner_id, created_at, updated_at) "
            "VALUES (1, 'doc', 0, 0, 1, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        conn.commit()
    finally:
        conn.close()

    _run_alembic(db_url, "upgrade", "head")

    conn = _connect(db_path)
    try:
        folder_columns = [row[1] for row in conn.execute("PRAGMA table_info(folders)")]
        assert "kind" in folder_columns
        # Existing rows backfill to 'user'; the ordinary «Общие» is untouched.
        assert (
            conn.execute("SELECT kind FROM folders WHERE id = 10").fetchone()[0]
            == "user"
        )
        assert (
            conn.execute("SELECT kind FROM folders WHERE id = 11").fetchone()[0]
            == "user"
        )
        # Exactly one shared root per existing user.
        rows = conn.execute(
            "SELECT owner_id, name, parent_id, kind FROM folders "
            "WHERE kind = 'shared' ORDER BY owner_id"
        ).fetchall()
        assert [row[0] for row in rows] == [1, 2, 3]
        assert all(
            row[1] == "Общие" and row[2] is None and row[3] == "shared"
            for row in rows
        )
        # Pre-existing rows are preserved.
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM folders").fetchone()[0] == 5
        assert {"document_shares", "document_share_blocks"} <= _table_names(db_path)

        # The partial unique index rejects a second shared root per user.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO folders (name, parent_id, owner_id, kind, "
                "created_at, updated_at) VALUES ('Общие', NULL, 1, 'shared', "
                "'2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
        conn.rollback()
        # A shared root for another user is allowed.
        conn.execute(
            "INSERT INTO users (id, username, created_at, updated_at) "
            "VALUES (4, 'dave', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO folders (name, parent_id, owner_id, kind, created_at, "
            "updated_at) VALUES ('Общие', NULL, 4, 'shared', "
            "'2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.commit()
        # The kind check constraint rejects invalid values.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO folders (name, parent_id, owner_id, kind, "
                "created_at, updated_at) VALUES ('x', NULL, NULL, 'bogus', "
                "'2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
        conn.rollback()

        # Inner organization under alice's shared root.
        root_id = conn.execute(
            "SELECT id FROM folders WHERE kind = 'shared' AND owner_id = 1"
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO folders (name, parent_id, owner_id, kind, created_at, "
            "updated_at) VALUES ('Inner', ?, 1, 'user', '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')",
            (root_id,),
        )
        conn.commit()

        # document_shares constraints.
        conn.execute(
            "INSERT INTO document_shares (document_id, recipient_user_id, "
            "permission, status, folder_id, created_at, updated_at) "
            "VALUES (1, 2, 'view', 'pending', NULL, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO document_shares (document_id, recipient_user_id, "
                "permission, status, created_at, updated_at) "
                "VALUES (1, 2, 'view', 'pending', '2026-01-01T00:00:00Z', "
                "'2026-01-01T00:00:00Z')"
            )
        conn.rollback()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO document_shares (document_id, recipient_user_id, "
                "permission, status, created_at, updated_at) "
                "VALUES (1, 3, 'bogus', 'pending', '2026-01-01T00:00:00Z', "
                "'2026-01-01T00:00:00Z')"
            )
        conn.rollback()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO document_shares (document_id, recipient_user_id, "
                "permission, status, created_at, updated_at) "
                "VALUES (1, 3, 'view', 'bogus', '2026-01-01T00:00:00Z', "
                "'2026-01-01T00:00:00Z')"
            )
        conn.rollback()

        # document_share_blocks uniqueness.
        conn.execute(
            "INSERT INTO document_share_blocks (blocker_user_id, sender_user_id, "
            "created_at) VALUES (1, 2, '2026-01-01T00:00:00Z')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO document_share_blocks (blocker_user_id, "
                "sender_user_id, created_at) VALUES (1, 2, "
                "'2026-01-01T00:00:00Z')"
            )
        conn.rollback()
    finally:
        conn.close()

    _run_alembic(db_url, "downgrade", "0009")
    conn = _connect(db_path)
    try:
        assert "kind" not in [
            row[1] for row in conn.execute("PRAGMA table_info(folders)")
        ]
        assert not ({"document_shares", "document_share_blocks"} & _table_names(db_path))
        # Shared roots and their subtrees are dropped; ordinary folders survive.
        assert conn.execute("SELECT COUNT(*) FROM folders").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
    finally:
        conn.close()

    _run_alembic(db_url, "upgrade", "head")
    conn = _connect(db_path)
    try:
        # Re-upgrade backfills exactly one root per user, no duplicates.
        rows = conn.execute(
            "SELECT owner_id FROM folders WHERE kind = 'shared' ORDER BY owner_id"
        ).fetchall()
        assert [row[0] for row in rows] == [1, 2, 3, 4]
        # The ordinary «Общие» remains kind='user' and coexists.
        assert (
            conn.execute("SELECT kind FROM folders WHERE id = 10").fetchone()[0]
            == "user"
        )
    finally:
        conn.close()


def _document_columns(db_path: Path) -> list[str]:
    conn = _connect(db_path)
    try:
        return [row[1] for row in conn.execute("PRAGMA table_info(documents)")]
    finally:
        conn.close()


def test_0007_creates_folders_and_folder_id_with_fk_and_downgrade(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "0006")

    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO documents "
            "(id, title, next_seq, next_version_seq, created_at, updated_at) "
            "VALUES (1, 'pre-existing', 0, 0, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        conn.commit()
    finally:
        conn.close()

    _run_alembic(db_url, "upgrade", "head")

    assert "folder_id" in _document_columns(db_path)
    conn = _connect(db_path)
    try:
        folder_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(folders)")
        }
        assert {
            "id",
            "name",
            "parent_id",
            "created_at",
            "updated_at",
        } <= folder_columns
        # Migration 0007 must never backfill folder organization.
        assert conn.execute("SELECT COUNT(*) FROM folders").fetchone()[0] == 0
        assert (
            conn.execute("SELECT folder_id FROM documents WHERE id = 1")
            .fetchone()[0]
            is None
        )

        conn.execute(
            "INSERT INTO folders (id, name, parent_id, created_at, updated_at) "
            "VALUES (10, 'root', NULL, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        conn.execute("UPDATE documents SET folder_id = 10 WHERE id = 1")
        conn.commit()
    finally:
        conn.close()

    # Foreign-key enforcement and ON DELETE SET NULL behavior.
    conn = _connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO documents "
                "(id, title, next_seq, next_version_seq, folder_id, "
                "created_at, updated_at) "
                "VALUES (2, 'bad', 0, 0, 999, '2026-01-01T00:00:00Z', "
                "'2026-01-01T00:00:00Z')"
            )
        conn.rollback()
        conn.execute("DELETE FROM folders WHERE id = 10")
        conn.commit()
        assert (
            conn.execute("SELECT folder_id FROM documents WHERE id = 1")
            .fetchone()[0]
            is None
        )
    finally:
        conn.close()

    _run_alembic(db_url, "downgrade", "0006")
    assert "folder_id" not in _document_columns(db_path)
    conn = _connect(db_path)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert "folders" not in tables
        # Documents are preserved across the downgrade.
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
    finally:
        conn.close()

    _run_alembic(db_url, "upgrade", "head")
    assert "folder_id" in _document_columns(db_path)
    conn = _connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM folders").fetchone()[0] == 0
        assert (
            conn.execute("SELECT folder_id FROM documents WHERE id = 1")
            .fetchone()[0]
            is None
        )
    finally:
        conn.close()


def _table_names(db_path: Path) -> set[str]:
    conn = _connect(db_path)
    try:
        return {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    finally:
        conn.close()


def test_0008_creates_empty_users_and_sessions_with_cascade_and_downgrade(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "0007")
    _run_alembic(db_url, "upgrade", "head")

    conn = _connect(db_path)
    try:
        assert {"users", "auth_sessions"} <= _table_names(db_path)
        # Migration 0008 must never create users or sessions.
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0

        conn.execute(
            "INSERT INTO users (id, username, password_hash, created_at, updated_at) "
            "VALUES (1, 'alice', NULL, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO auth_sessions "
            "(id, user_id, token_digest, created_at, expires_at, last_seen_at) "
            "VALUES (10, 1, ?, '2026-01-01T00:00:00Z', '2027-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')",
            ("ab" * 32,),
        )
        conn.commit()

        # Unique username and unique token digest constraints.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO users (id, username, created_at, updated_at) "
                "VALUES (2, 'alice', '2026-01-01T00:00:00Z', "
                "'2026-01-01T00:00:00Z')"
            )
        conn.rollback()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO auth_sessions "
                "(id, user_id, token_digest, created_at, expires_at, last_seen_at) "
                "VALUES (11, 1, ?, '2026-01-01T00:00:00Z', "
                "'2027-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
                ("ab" * 32,),
            )
        conn.rollback()

        # User deletion cascades sessions.
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("DELETE FROM users WHERE id = 1")
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0
    finally:
        conn.close()

    _run_alembic(db_url, "downgrade", "0007")
    assert not ({"users", "auth_sessions"} & _table_names(db_path))

    _run_alembic(db_url, "upgrade", "head")
    conn = _connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0
    finally:
        conn.close()


def test_0009_ownership_columns_null_and_rows_settings_survive(
    db_path: Path, db_url: str
) -> None:
    _run_alembic(db_url, "upgrade", "0007")

    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO documents "
            "(id, title, next_seq, next_version_seq, created_at, updated_at) "
            "VALUES (1, 'pre-existing', 0, 0, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO folders (id, name, parent_id, created_at, updated_at) "
            "VALUES (10, 'root', NULL, '2026-01-01T00:00:00Z', "
            "'2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO app_settings (key, value) VALUES (?, ?)",
            ("llm.api_key", '"gAAAAABcfake-ciphertext-token-0001"'),
        )
        conn.execute(
            "INSERT INTO app_settings (key, value) VALUES (?, ?)",
            ("semantic.embedding_model", '"bge-m3"'),
        )
        conn.commit()
        before_docs = conn.execute(
            "SELECT id, title, next_seq, next_version_seq, folder_id, "
            "created_at, updated_at FROM documents ORDER BY id"
        ).fetchall()
        before_folders = conn.execute(
            "SELECT id, name, parent_id, created_at, updated_at "
            "FROM folders ORDER BY id"
        ).fetchall()
        before_settings = conn.execute(
            "SELECT key, value FROM app_settings ORDER BY key"
        ).fetchall()
    finally:
        conn.close()

    _run_alembic(db_url, "upgrade", "head")

    conn = _connect(db_path)
    try:
        assert "owner_id" in _document_columns(db_path)
        folder_columns = [row[1] for row in conn.execute("PRAGMA table_info(folders)")]
        assert "owner_id" in folder_columns
        # No bootstrap user, no ownership backfill.
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        assert (
            conn.execute("SELECT owner_id FROM documents WHERE id = 1")
            .fetchone()[0]
            is None
        )
        assert (
            conn.execute("SELECT owner_id FROM folders WHERE id = 10")
            .fetchone()[0]
            is None
        )
        # Pre-auth rows and settings survive byte-exactly.
        assert conn.execute(
            "SELECT id, title, next_seq, next_version_seq, folder_id, "
            "created_at, updated_at FROM documents ORDER BY id"
        ).fetchall() == before_docs
        assert conn.execute(
            "SELECT id, name, parent_id, created_at, updated_at "
            "FROM folders ORDER BY id"
        ).fetchall() == before_folders
        assert conn.execute(
            "SELECT key, value FROM app_settings ORDER BY key"
        ).fetchall() == before_settings

        # RESTRICT: an owned row blocks user deletion; unknown owners rejected.
        conn.execute("PRAGMA foreign_keys=ON")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO documents "
                "(id, title, next_seq, next_version_seq, owner_id, "
                "created_at, updated_at) "
                "VALUES (2, 'bad', 0, 0, 999, '2026-01-01T00:00:00Z', "
                "'2026-01-01T00:00:00Z')"
            )
        conn.rollback()
        conn.execute(
            "INSERT INTO users (id, username, created_at, updated_at) "
            "VALUES (1, 'alice', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.execute("UPDATE documents SET owner_id = 1 WHERE id = 1")
        conn.commit()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM users WHERE id = 1")
        conn.rollback()
    finally:
        conn.close()

    _run_alembic(db_url, "downgrade", "0007")
    assert "owner_id" not in _document_columns(db_path)
    conn = _connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM folders").fetchone()[0] == 1
        assert conn.execute(
            "SELECT key, value FROM app_settings ORDER BY key"
        ).fetchall() == before_settings
    finally:
        conn.close()

    _run_alembic(db_url, "upgrade", "head")
    conn = _connect(db_path)
    try:
        assert (
            conn.execute("SELECT owner_id FROM documents WHERE id = 1")
            .fetchone()[0]
            is None
        )
        assert (
            conn.execute("SELECT owner_id FROM folders WHERE id = 10")
            .fetchone()[0]
            is None
        )
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
    finally:
        conn.close()


def test_0011_adds_last_seen_at_and_backfills_from_created_at(
    db_path: Path, db_url: str
) -> None:
    """Migration 0011 adds last_seen_at to auth_sessions and backfills from created_at."""
    _run_alembic(db_url, "upgrade", "0010")

    conn = _connect(db_path)
    try:
        # Insert a user and session before the migration.
        conn.execute(
            "INSERT INTO users (id, username, password_hash, created_at, updated_at) "
            "VALUES (1, 'alice', NULL, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO auth_sessions "
            "(id, user_id, token_digest, created_at, expires_at) "
            "VALUES (10, 1, ?, '2026-01-01T00:00:00Z', '2027-01-01T00:00:00Z')",
            ("ab" * 32,),
        )
        conn.commit()
    finally:
        conn.close()

    # Run the migration.
    _run_alembic(db_url, "upgrade", "head")

    conn = _connect(db_path)
    try:
        # Verify last_seen_at column exists.
        columns = [row[1] for row in conn.execute("PRAGMA table_info(auth_sessions)")]
        assert "last_seen_at" in columns

        # Verify backfill from created_at.
        row = conn.execute(
            "SELECT created_at, last_seen_at FROM auth_sessions WHERE id = 10"
        ).fetchone()
        assert row[0] == row[1]  # last_seen_at should equal created_at

        # Verify user and session rows survive.
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 1
    finally:
        conn.close()

    # Test downgrade.
    _run_alembic(db_url, "downgrade", "0010")

    conn = _connect(db_path)
    try:
        # Verify last_seen_at column is removed.
        columns = [row[1] for row in conn.execute("PRAGMA table_info(auth_sessions)")]
        assert "last_seen_at" not in columns

        # Verify user and session rows survive.
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 1
    finally:
        conn.close()

    # Test re-upgrade.
    _run_alembic(db_url, "upgrade", "head")

    conn = _connect(db_path)
    try:
        # Verify last_seen_at column exists again.
        columns = [row[1] for row in conn.execute("PRAGMA table_info(auth_sessions)")]
        assert "last_seen_at" in columns

        # Verify user and session rows survive.
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 1
    finally:
        conn.close()


def test_0012_creates_auth_login_failures_table(
    db_path: Path, db_url: str
) -> None:
    """Migration 0012 creates auth_login_failures table with indexes."""
    _run_alembic(db_url, "upgrade", "0011")

    # Run the migration.
    _run_alembic(db_url, "upgrade", "head")

    conn = _connect(db_path)
    try:
        # Verify table exists.
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        ]
        assert "auth_login_failures" in tables

        # Verify columns.
        columns = [row[1] for row in conn.execute("PRAGMA table_info(auth_login_failures)")]
        assert "id" in columns
        assert "ip" in columns
        assert "username" in columns
        assert "created_at" in columns
        assert "pair_cleared_at" in columns

        # Verify indexes.
        indexes = [row[1] for row in conn.execute("PRAGMA index_list(auth_login_failures)")]
        assert "ix_auth_login_failures_ip_created_at" in indexes
        assert "ix_auth_login_failures_ip_username_created_at" in indexes
        assert "ix_auth_login_failures_created_at" in indexes
    finally:
        conn.close()

    # Test downgrade.
    _run_alembic(db_url, "downgrade", "0011")

    conn = _connect(db_path)
    try:
        # Verify table is removed.
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        ]
        assert "auth_login_failures" not in tables
    finally:
        conn.close()

    # Test re-upgrade.
    _run_alembic(db_url, "upgrade", "head")

    conn = _connect(db_path)
    try:
        # Verify table exists again.
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        ]
        assert "auth_login_failures" in tables
    finally:
        conn.close()
