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