"""CLI user management: lifecycle, password input rules, adoption, purge."""

import asyncio
import sys
from datetime import timedelta
from io import BytesIO
from types import SimpleNamespace

import pytest
from sqlalchemy import func, select

from scribe import cli
from scribe.db import utcnow
from scribe.models import AuthSession, Document, Folder, SemanticIndexState, User
from scribe.services.auth import (
    canonicalize_username,
    hash_password,
    token_digest,
    verify_password,
)

VALID_PASSWORD = "correct-horse-battery"
NEW_PASSWORD = "new-correct-horse"
# 256 Unicode chars == 1024 UTF-8 bytes: the largest policy-valid password.
# Cased astral letters: 128 uppercase + 128 lowercase = 2 classes, satisfies policy.
MAX_BYTES_PASSWORD = "\U00010400" * 128 + "\U00010428" * 128


def _with_session(db_path: str, fn):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    async def run():
        engine = create_async_engine(db_path)
        maker = async_sessionmaker(engine, expire_on_commit=False)
        async with maker() as session:
            result = await fn(session)
        await engine.dispose()
        return result

    return asyncio.run(run())


def _run_main(
    argv: list[str],
    *,
    stdin_bytes: bytes | None = None,
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> int:
    if stdin_bytes is not None:
        assert monkeypatch is not None
        monkeypatch.setattr(
            sys, "stdin", SimpleNamespace(buffer=BytesIO(stdin_bytes))
        )
    try:
        cli.main(argv)
    except SystemExit as exc:
        return int(exc.code)
    return 0


def _create_user(db_path: str, username: str, password: str = VALID_PASSWORD) -> int:
    async def run(session):
        user = User(
            username=canonicalize_username(username),
            password_hash=hash_password(password),
        )
        session.add(user)
        await session.commit()
        return int(user.id)

    return _with_session(db_path, run)


def _seed_docs(db_path: str, count: int, owner_id: int | None = None) -> list[int]:
    async def run(session):
        ids = []
        for index in range(count):
            doc = Document(title=f"doc-{index}", owner_id=owner_id)
            session.add(doc)
            await session.flush()
            ids.append(int(doc.id))
        await session.commit()
        return ids

    return _with_session(db_path, run)


def _seed_folders(
    db_path: str, specs: list[tuple[str, int | None, int | None]]
) -> list[int]:
    """specs: (name, owner_id, parent_id)."""
    async def run(session):
        ids = []
        for name, owner_id, parent_id in specs:
            folder = Folder(name=name, owner_id=owner_id, parent_id=parent_id)
            session.add(folder)
            await session.flush()
            ids.append(int(folder.id))
        await session.commit()
        return ids

    return _with_session(db_path, run)


def _seed_semantic(db_path: str, doc_ids: list[int]) -> None:
    async def run(session):
        for doc_id in doc_ids:
            session.add(
                SemanticIndexState(
                    document_id=doc_id, dirty_seq=1, indexed_seq=1, cleanup_seq=1
                )
            )
        await session.commit()

    _with_session(db_path, run)


def _seed_sessions(db_path: str, user_ids: list[int]) -> None:
    async def run(session):
        for index, user_id in enumerate(user_ids):
            session.add(
                AuthSession(
                    user_id=user_id,
                    token_digest=token_digest(f"tok-{index}"),
                    created_at=utcnow(),
                    expires_at=utcnow() + timedelta(days=1),
                )
            )
        await session.commit()

    _with_session(db_path, run)


def _user_count(db_path: str) -> int:
    return _with_session(
        db_path,
        lambda session: session.scalar(
            select(func.count()).select_from(User)
        ),
    )


def _username_of(db_path: str, user_id: int) -> str | None:
    return _with_session(
        db_path,
        lambda session: session.scalar(
            select(User.username).where(User.id == user_id)
        ),
    )


def _owner_of(db_path: str, doc_id: int) -> int | None:
    return _with_session(
        db_path,
        lambda session: session.scalar(
            select(Document.owner_id).where(Document.id == doc_id)
        ),
    )


# --- add / list ----------------------------------------------------------------


def test_add_list_and_no_password_leak(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_main(
        ["user", "add", "Igor", "--password-stdin"],
        stdin_bytes=(VALID_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "user_created username=igor" in captured.out
    assert VALID_PASSWORD not in captured.out + captured.err

    code = _run_main(["user", "list"])
    assert code == 0
    captured = capsys.readouterr()
    assert "username=igor" in captured.out
    assert VALID_PASSWORD not in captured.out

    stored = _with_session(
        scratch_db,
        lambda session: session.scalar(
            select(User.password_hash).where(User.username == "igor")
        ),
    )
    assert stored is not None
    assert stored != VALID_PASSWORD
    assert stored.startswith("$argon2")
    assert verify_password(stored, VALID_PASSWORD)


def test_add_interactive_getpass(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prompts = iter([VALID_PASSWORD, VALID_PASSWORD])
    monkeypatch.setattr(
        cli, "getpass", SimpleNamespace(getpass=lambda prompt: next(prompts))
    )
    code = _run_main(["user", "add", "bob"])
    assert code == 0
    assert "user_created username=bob" in capsys.readouterr().out
    assert _user_count(scratch_db) == 1


def test_interactive_mismatch_no_write(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prompts = iter([VALID_PASSWORD, "different-password"])
    monkeypatch.setattr(
        cli, "getpass", SimpleNamespace(getpass=lambda prompt: next(prompts))
    )
    code = _run_main(["user", "add", "bob"])
    assert code == 2
    assert "password_mismatch" in capsys.readouterr().err
    assert _user_count(scratch_db) == 0


def test_duplicate_username_differing_only_by_case(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_main(
        ["user", "add", "Igor", "--password-stdin"],
        stdin_bytes=(VALID_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    code = _run_main(
        ["user", "add", "igor", "--password-stdin"],
        stdin_bytes=(VALID_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 1
    assert "username_taken" in capsys.readouterr().err
    assert _user_count(scratch_db) == 1


def test_password_argv_rejected(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_main(["user", "add", "bob", "--password", "secret123"])
    assert code == 2
    captured = capsys.readouterr()
    assert "password_must_not_be_an_argument" in captured.err
    assert "secret123" not in captured.err + captured.out
    assert _user_count(scratch_db) == 0


def test_list_empty(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_main(["user", "list"])
    assert code == 0
    assert capsys.readouterr().out == ""


def test_user_command_disposes_engine_in_same_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, int]] = []

    async def fake_user_command(args: object) -> int:
        events.append(("user", id(asyncio.get_running_loop())))
        return 0

    async def fake_dispose_engine() -> None:
        events.append(("dispose", id(asyncio.get_running_loop())))

    monkeypatch.setattr(cli, "_user_command", fake_user_command)
    monkeypatch.setattr(cli.db_module, "dispose_engine", fake_dispose_engine)
    code = _run_main(["user", "list"])
    assert code == 0
    assert [name for name, _loop_id in events] == ["user", "dispose"]
    assert events[0][1] == events[1][1]


def test_list_shows_audit_fields_without_password_material(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    alice_id = _create_user(scratch_db, "alice")
    _seed_docs(scratch_db, 2, owner_id=alice_id)
    _seed_folders(scratch_db, [("root", alice_id, None), ("child", alice_id, None)])
    _create_user(scratch_db, "bob")
    code = _run_main(["user", "list"])
    assert code == 0
    out = capsys.readouterr().out
    alice_line = next(
        line for line in out.splitlines() if "username=alice" in line
    )
    assert alice_line.startswith(f"id={alice_id} username=alice created_at=")
    assert "documents=2 folders=2" in alice_line
    bob_line = next(line for line in out.splitlines() if "username=bob" in line)
    assert "username=bob created_at=" in bob_line
    assert "documents=0 folders=0" in bob_line
    assert "$argon2" not in out
    assert VALID_PASSWORD not in out


# --- stdin byte cap boundaries -------------------------------------------------


def test_stdin_1024_bytes_valid(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = _run_main(
        ["user", "add", "bob", "--password-stdin"],
        stdin_bytes=MAX_BYTES_PASSWORD.encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    assert _user_count(scratch_db) == 1


def test_stdin_1024_bytes_plus_lf_valid(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = _run_main(
        ["user", "add", "bob", "--password-stdin"],
        stdin_bytes=(MAX_BYTES_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    assert _user_count(scratch_db) == 1


def test_stdin_1024_bytes_plus_crlf_valid(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = _run_main(
        ["user", "add", "bob", "--password-stdin"],
        stdin_bytes=(MAX_BYTES_PASSWORD + "\r\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    assert _user_count(scratch_db) == 1


def test_stdin_oversized_password_rejected_without_write(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 257 ASCII chars: under the raw cap but over the 256-char policy limit.
    code = _run_main(
        ["user", "add", "bob", "--password-stdin"],
        stdin_bytes=("a" * 257 + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 2
    assert "invalid_password" in capsys.readouterr().err
    assert _user_count(scratch_db) == 0


def test_stdin_1027_raw_bytes_rejected_without_write(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_main(
        ["user", "add", "bob", "--password-stdin"],
        stdin_bytes=("a" * 1026 + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 2
    assert "invalid_password" in capsys.readouterr().err
    assert _user_count(scratch_db) == 0


def test_stdin_invalid_utf8_rejected_without_write(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_main(
        ["user", "add", "bob", "--password-stdin"],
        stdin_bytes=b"\xff" * 8,
        monkeypatch=monkeypatch,
    )
    assert code == 2
    assert "invalid_password" in capsys.readouterr().err
    assert _user_count(scratch_db) == 0


# --- edit ----------------------------------------------------------------------


def test_edit_requires_at_least_one_change(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _create_user(scratch_db, "alice")
    code = _run_main(["user", "edit", "alice"])
    assert code == 2
    assert "no_changes_requested" in capsys.readouterr().err


def test_edit_rename_canonicalizes_and_succeeds(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    user_id = _create_user(scratch_db, "alice")
    code = _run_main(["user", "edit", "alice", "--new-name", "  BOB  "])
    assert code == 0
    assert "user_updated username=bob" in capsys.readouterr().out
    assert _username_of(scratch_db, user_id) == "bob"


def test_edit_rename_duplicate_rejected(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    alice_id = _create_user(scratch_db, "alice")
    _create_user(scratch_db, "bob")
    code = _run_main(["user", "edit", "alice", "--new-name", "BOB"])
    assert code == 1
    assert "username_taken" in capsys.readouterr().err
    assert _username_of(scratch_db, alice_id) == "alice"


def test_edit_reset_revokes_all_sessions(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    user_id = _create_user(scratch_db, "alice")
    _seed_sessions(scratch_db, [user_id, user_id])
    code = _run_main(
        ["user", "edit", "alice", "--reset-password", "--password-stdin"],
        stdin_bytes=(NEW_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    assert "sessions_revoked=2" in capsys.readouterr().out
    remaining = _with_session(
        scratch_db,
        lambda session: session.scalar(
            select(func.count()).select_from(AuthSession)
        ),
    )
    assert remaining == 0
    stored = _with_session(
        scratch_db,
        lambda session: session.scalar(
            select(User.password_hash).where(User.id == user_id)
        ),
    )
    assert stored is not None
    assert verify_password(stored, NEW_PASSWORD)
    assert not verify_password(stored, VALID_PASSWORD)


def test_edit_unknown_user(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_main(["user", "edit", "ghost", "--new-name", "phantom"])
    assert code == 1
    assert "user_not_found" in capsys.readouterr().err


# --- delete --------------------------------------------------------------------


def test_delete_without_owned_data_succeeds(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    user_id = _create_user(scratch_db, "alice")
    code = _run_main(["user", "delete", "alice"])
    assert code == 0
    assert "user_deleted username=alice" in capsys.readouterr().out
    assert _user_count(scratch_db) == 0
    assert _username_of(scratch_db, user_id) is None


def test_delete_refuses_owned_data_without_purge(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    user_id = _create_user(scratch_db, "alice")
    doc_ids = _seed_docs(scratch_db, 1, owner_id=user_id)
    code = _run_main(["user", "delete", "alice"])
    assert code == 1
    assert "user_owns_data" in capsys.readouterr().err
    assert _user_count(scratch_db) == 1
    assert _owner_of(scratch_db, doc_ids[0]) == user_id


def test_delete_purge_requires_typed_confirmation(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    user_id = _create_user(scratch_db, "alice")
    doc_ids = _seed_docs(scratch_db, 1, owner_id=user_id)
    monkeypatch.setattr("builtins.input", lambda prompt="": "wrong")
    code = _run_main(["user", "delete", "alice", "--purge"])
    assert code == 1
    assert "confirmation_mismatch" in capsys.readouterr().err
    assert _user_count(scratch_db) == 1

    monkeypatch.setattr("builtins.input", lambda prompt="": "alice")
    code = _run_main(["user", "delete", "alice", "--purge"])
    assert code == 0
    assert _user_count(scratch_db) == 0
    assert _owner_of(scratch_db, doc_ids[0]) is None


def test_delete_purge_yes_skips_confirmation(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    user_id = _create_user(scratch_db, "alice")
    doc_ids = _seed_docs(scratch_db, 2, owner_id=user_id)
    code = _run_main(["user", "delete", "alice", "--purge", "--yes"])
    assert code == 0
    assert "documents_deleted=2" in capsys.readouterr().out
    assert _user_count(scratch_db) == 0
    assert all(_owner_of(scratch_db, doc_id) is None for doc_id in doc_ids)


def test_purge_interruption_is_rerunnable(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alice_id = _create_user(scratch_db, "alice")
    bob_id = _create_user(scratch_db, "bob")
    alice_docs = _seed_docs(scratch_db, 2, owner_id=alice_id)
    bob_docs = _seed_docs(scratch_db, 1, owner_id=bob_id)

    real_delete_document = cli.delete_document
    calls = {"n": 0}

    async def flaky(session, doc_id):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected")
        return await real_delete_document(session, doc_id)

    monkeypatch.setattr(cli, "delete_document", flaky)
    with pytest.raises(RuntimeError):
        _run_main(["user", "delete", "alice", "--purge", "--yes"])

    # First document was committed; the rest of alice's data and bob survive.
    assert _owner_of(scratch_db, alice_docs[0]) is None
    assert _owner_of(scratch_db, alice_docs[1]) == alice_id
    assert _owner_of(scratch_db, bob_docs[0]) == bob_id
    assert _user_count(scratch_db) == 2

    code = _run_main(["user", "delete", "alice", "--purge", "--yes"])
    assert code == 0
    assert _owner_of(scratch_db, alice_docs[1]) is None
    assert _user_count(scratch_db) == 1
    assert _owner_of(scratch_db, bob_docs[0]) == bob_id


def test_purge_deletes_owned_folders_leaf_first(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    user_id = _create_user(scratch_db, "alice")
    folder_ids = _seed_folders(
        scratch_db,
        [("parent", user_id, None), ("child", user_id, None)],
    )
    # Re-parent the child under the parent after creation.
    _with_session(
        scratch_db,
        lambda session: _reparent(session, folder_ids[1], folder_ids[0]),
    )

    code = _run_main(["user", "delete", "alice", "--purge", "--yes"])
    assert code == 0
    assert "folders_deleted=2" in capsys.readouterr().out
    remaining = _with_session(
        scratch_db,
        lambda session: session.scalar(
            select(func.count()).select_from(Folder)
        ),
    )
    assert remaining == 0


async def _reparent(session, folder_id: int, parent_id: int) -> None:
    folder = await session.get(Folder, folder_id)
    assert folder is not None
    folder.parent_id = parent_id
    await session.commit()


def test_purge_folder_with_foreign_doc_fails_safely(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    alice_id = _create_user(scratch_db, "alice")
    bob_id = _create_user(scratch_db, "bob")
    folder_ids = _seed_folders(scratch_db, [("owned", alice_id, None)])
    foreign_docs = _seed_docs(scratch_db, 1, owner_id=bob_id)
    _with_session(
        scratch_db,
        lambda session: _move_doc(session, foreign_docs[0], folder_ids[0]),
    )

    code = _run_main(["user", "delete", "alice", "--purge", "--yes"])
    assert code == 1
    assert "folder_not_empty" in capsys.readouterr().err
    # Foreign data untouched; command left rerunnable.
    assert _owner_of(scratch_db, foreign_docs[0]) == bob_id
    assert _user_count(scratch_db) == 2


async def _move_doc(session, doc_id: int, folder_id: int) -> None:
    doc = await session.get(Document, doc_id)
    assert doc is not None
    doc.folder_id = folder_id
    await session.commit()


# --- shared system root compatibility ------------------------------------------


def _shared_roots(db_path: str, owner_id: int) -> list[tuple[int, str, int | None]]:
    async def run(session):
        rows = (
            await session.execute(
                select(Folder.id, Folder.name, Folder.parent_id).where(
                    Folder.owner_id == owner_id, Folder.kind == "shared"
                )
            )
        ).all()
        return [(int(folder_id), name, parent_id) for folder_id, name, parent_id in rows]

    return _with_session(db_path, run)


def test_user_add_creates_shared_root(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = _run_main(
        ["user", "add", "alice", "--password-stdin"],
        stdin_bytes=(VALID_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    user_id = _with_session(
        scratch_db,
        lambda session: session.scalar(
            select(User.id).where(User.username == "alice")
        ),
    )
    roots = _shared_roots(scratch_db, int(user_id))
    assert len(roots) == 1
    assert roots[0][1] == "Общие"
    assert roots[0][2] is None


def test_delete_user_with_bare_shared_root_without_purge(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_main(
        ["user", "add", "alice", "--password-stdin"],
        stdin_bytes=(VALID_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    code = _run_main(["user", "delete", "alice"])
    assert code == 0
    assert "user_deleted username=alice" in capsys.readouterr().out
    assert _user_count(scratch_db) == 0
    remaining = _with_session(
        scratch_db,
        lambda session: session.scalar(
            select(func.count()).select_from(Folder)
        ),
    )
    assert remaining == 0


def test_delete_user_with_shared_inner_folder_requires_purge(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_main(
        ["user", "add", "alice", "--password-stdin"],
        stdin_bytes=(VALID_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    user_id = _with_session(
        scratch_db,
        lambda session: session.scalar(
            select(User.id).where(User.username == "alice")
        ),
    )
    root_id = _shared_roots(scratch_db, int(user_id))[0][0]
    _seed_folders(scratch_db, [("Inner", int(user_id), root_id)])

    code = _run_main(["user", "delete", "alice"])
    assert code == 1
    assert "user_owns_data" in capsys.readouterr().err
    assert _user_count(scratch_db) == 1

    code = _run_main(["user", "delete", "alice", "--purge", "--yes"])
    assert code == 0
    out = capsys.readouterr().out
    assert "folders_deleted=2" in out
    assert _user_count(scratch_db) == 0
    remaining = _with_session(
        scratch_db,
        lambda session: session.scalar(
            select(func.count()).select_from(Folder)
        ),
    )
    assert remaining == 0


# --- adoption ------------------------------------------------------------------


def test_add_adopt_unowned_counts_and_second_run_zero(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _seed_docs(scratch_db, 2)
    _seed_folders(scratch_db, [("f1", None, None), ("f2", None, None)])
    code = _run_main(
        ["user", "add", "igor", "--adopt-unowned", "--password-stdin"],
        stdin_bytes=(VALID_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    assert "documents_adopted=2 folders_adopted=2" in capsys.readouterr().out

    code = _run_main(["user", "adopt-unowned", "igor"])
    assert code == 0
    assert "documents_adopted=0 folders_adopted=0" in capsys.readouterr().out


def test_adopt_never_reassigns_owned_rows(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alice_id = _create_user(scratch_db, "alice")
    alice_docs = _seed_docs(scratch_db, 1, owner_id=alice_id)
    free_docs = _seed_docs(scratch_db, 1)
    code = _run_main(
        ["user", "add", "igor", "--adopt-unowned", "--password-stdin"],
        stdin_bytes=(VALID_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    assert _owner_of(scratch_db, alice_docs[0]) == alice_id
    assert _owner_of(scratch_db, free_docs[0]) is not None


def test_adopt_atomic_failure_leaves_no_drift(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_ids = _seed_docs(scratch_db, 1)
    _seed_semantic(scratch_db, doc_ids)

    async def raiser(session, doc_id, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(cli, "mark_document_dirty", raiser)
    with pytest.raises(RuntimeError):
        _run_main(
            ["user", "add", "igor", "--adopt-unowned", "--password-stdin"],
            stdin_bytes=(VALID_PASSWORD + "\n").encode(),
            monkeypatch=monkeypatch,
        )
    assert _user_count(scratch_db) == 0
    assert _owner_of(scratch_db, doc_ids[0]) is None


def test_adopt_redirties_existing_semantic_rows_only(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracked_ids = _seed_docs(scratch_db, 1)
    untracked_ids = _seed_docs(scratch_db, 1)
    _seed_semantic(scratch_db, tracked_ids)
    code = _run_main(
        ["user", "add", "igor", "--adopt-unowned", "--password-stdin"],
        stdin_bytes=(VALID_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    state = _with_session(
        scratch_db,
        lambda session: session.get(SemanticIndexState, tracked_ids[0]),
    )
    assert state is not None
    assert int(state.dirty_seq) == 2
    assert int(state.indexed_seq) == 1
    untracked = _with_session(
        scratch_db,
        lambda session: session.get(SemanticIndexState, untracked_ids[0]),
    )
    assert untracked is None


def test_adopt_redirty_iterates_returned_adopted_ids(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Redirtying must iterate exactly the IDs returned by the guarded UPDATE,
    # not a preselected snapshot: every adopted document is passed through,
    # untracked ones are no-ops.
    tracked_ids = _seed_docs(scratch_db, 1)
    untracked_ids = _seed_docs(scratch_db, 1)
    _seed_semantic(scratch_db, tracked_ids)
    recorded: list[int] = []
    real_mark = cli.mark_document_dirty

    async def recorder(session, doc_id, **kwargs):
        recorded.append(int(doc_id))
        return await real_mark(session, doc_id, **kwargs)

    monkeypatch.setattr(cli, "mark_document_dirty", recorder)
    code = _run_main(
        ["user", "add", "igor", "--adopt-unowned", "--password-stdin"],
        stdin_bytes=(VALID_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    assert sorted(recorded) == sorted(tracked_ids + untracked_ids)
    state = _with_session(
        scratch_db,
        lambda session: session.get(SemanticIndexState, tracked_ids[0]),
    )
    assert state is not None
    assert int(state.dirty_seq) == 2


def test_adopt_unowned_unknown_user(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_main(["user", "adopt-unowned", "ghost"])
    assert code == 1
    assert "user_not_found" in capsys.readouterr().err


# --- configured admin warnings -------------------------------------------------


def test_admin_rename_warns_but_proceeds(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("SCRIBE_ADMIN_USERNAME", "igor")
    user_id = _create_user(scratch_db, "igor")
    code = _run_main(["user", "edit", "igor", "--new-name", "root"])
    assert code == 0
    captured = capsys.readouterr()
    assert "warning" in captured.err
    assert "SCRIBE_ADMIN_USERNAME" in captured.err
    assert _username_of(scratch_db, user_id) == "root"


def test_admin_password_reset_emits_no_warning(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    user_id = _create_user(scratch_db, "testadmin")
    _seed_sessions(scratch_db, [user_id])
    code = _run_main(
        ["user", "edit", "testadmin", "--reset-password", "--password-stdin"],
        stdin_bytes=(NEW_PASSWORD + "\n").encode(),
        monkeypatch=monkeypatch,
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "sessions_revoked=1" in captured.out
    assert "configured admin" not in captured.err
    stored = _with_session(
        scratch_db,
        lambda session: session.scalar(
            select(User.password_hash).where(User.id == user_id)
        ),
    )
    assert stored is not None
    assert verify_password(stored, NEW_PASSWORD)
    assert not verify_password(stored, VALID_PASSWORD)


def test_admin_rename_emits_warning_after_success(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    user_id = _create_user(scratch_db, "testadmin")
    code = _run_main(["user", "edit", "testadmin", "--new-name", "newadmin"])
    assert code == 0
    captured = capsys.readouterr()
    assert "user_updated username=newadmin" in captured.out
    assert "configured admin" in captured.err
    assert _username_of(scratch_db, user_id) == "newadmin"


def test_admin_rename_missing_user_emits_no_warning(
    scratch_db: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = _run_main(["user", "edit", "testadmin", "--new-name", "newadmin"])
    assert code == 1
    captured = capsys.readouterr()
    assert "user_not_found" in captured.err
    assert "configured admin" not in captured.err


def test_admin_delete_warns_but_proceeds(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("SCRIBE_ADMIN_USERNAME", "igor")
    _create_user(scratch_db, "igor")
    code = _run_main(["user", "delete", "igor", "--yes"])
    assert code == 0
    captured = capsys.readouterr()
    assert "warning" in captured.err
    assert _user_count(scratch_db) == 0


def test_invalid_admin_env_never_blocks(
    scratch_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("SCRIBE_ADMIN_USERNAME", "INVALID NAME!")
    _create_user(scratch_db, "alice")
    code = _run_main(["user", "delete", "alice", "--yes"])
    assert code == 0
    assert "warning" not in capsys.readouterr().err