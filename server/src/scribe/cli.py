import argparse
import asyncio
import concurrent.futures
import getpass
import json
import os
import sys
import time
from collections.abc import Coroutine
from typing import Any, cast

import uvicorn
from sqlalchemy import CursorResult, delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from scribe import db as db_module
from scribe.app import create_app
from scribe.config import get_settings
from scribe.crypto import SecretKeyNotConfiguredError
from scribe.models import (
    AuthSession,
    Document,
    DocumentShare,
    Folder,
    SemanticIndexState,
    User,
)
from scribe.semantic import check as semantic_check_module
from scribe.semantic import indexer as indexer_module
from scribe.semantic.chunking import chunk_blocks, chunk_point_id
from scribe.semantic.errors import SemanticError
from scribe.semantic.outbox import claim_document, mark_document_dirty
from scribe.services import sharing as sharing_service
from scribe.services.auth import (
    AuthValidationError,
    canonicalize_username,
    hash_password,
)
from scribe.services.documents import delete_document
from scribe.services.folders import FolderNotEmptyError, delete_folder
from scribe.services.settings import (
    InvalidLlmKeyError,
    KeyStatus,
    SemanticSettings,
    set_llm_key,
)


def _run_coroutine[T](coro: Coroutine[Any, Any, T]) -> T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


REINDEX_CLAIM_WAIT_TIMEOUT_S = indexer_module.DEFAULT_CLAIM_WAIT_TIMEOUT_S
REINDEX_CLAIM_WAIT_INTERVAL_S = indexer_module.DEFAULT_CLAIM_WAIT_INTERVAL_S
MISSING_COLLECTION_CODES = indexer_module.MISSING_COLLECTION_CODES


async def _set_llm_key_from_stdin() -> KeyStatus:
    raw_key = sys.stdin.read()
    async with db_module.session_scope() as session:
        status = await set_llm_key(session, raw_key)
    await db_module.dispose_engine()
    return status


def run_server() -> None:
    settings = get_settings()
    uvicorn.run(
        create_app(),
        host=settings.host,
        port=settings.port,
        workers=1,
        ws_max_size=65536,
        log_level="info",
        # Scribe's forwarded_context() is the only forwarding handler; never
        # let uvicorn rewrite scope client/scheme from X-Forwarded-* headers.
        proxy_headers=False,
    )


async def _load_semantic(
    indexer: indexer_module.SemanticIndexer,
) -> SemanticSettings:
    semantic = await indexer._load_semantic()
    if semantic is None:
        return SemanticSettings()
    return semantic


async def _select_document_ids(
    sessionmaker: Any,
    *,
    doc_id: int | None,
    all_documents: bool,
) -> list[int]:
    if doc_id is not None:
        return [doc_id]
    if not all_documents:
        return []
    async with sessionmaker() as session:
        current = list(
            (
                await session.execute(
                    select(Document.id).order_by(Document.id.asc())
                )
            )
            .scalars()
            .all()
        )
        tracked = list(
            (
                await session.execute(
                    select(SemanticIndexState.document_id).order_by(
                        SemanticIndexState.document_id.asc()
                    )
                )
            )
            .scalars()
            .all()
        )
        await session.rollback()
    return sorted({int(item) for item in current} | {int(item) for item in tracked})


async def _resolve_clients(
    indexer: indexer_module.SemanticIndexer,
    semantic: SemanticSettings,
) -> indexer_module.SemanticClients:
    return await indexer._resolve_clients(semantic)


async def _dry_run_document(
    indexer: indexer_module.SemanticIndexer,
    doc_id: int,
    semantic: SemanticSettings,
    clients: indexer_module.SemanticClients | None,
) -> dict[str, int]:
    snapshot = await indexer._read_snapshot(doc_id)
    chunks = (
        chunk_blocks(snapshot.blocks, semantic.embedding_model)
        if snapshot is not None
        else []
    )
    desired_by_id = {
        chunk_point_id(doc_id, chunk.key): chunk for chunk in chunks
    }
    existing: list[dict[str, Any]] = []
    collection_missing = True
    if semantic.enabled and semantic.qdrant_url and clients is not None:
        try:
            existing = await clients.qdrant.scroll_document(
                semantic.index_collection, doc_id
            )
            collection_missing = False
        except SemanticError as exc:
            if exc.code not in MISSING_COLLECTION_CODES:
                raise
            existing = []
            collection_missing = True
        except Exception as exc:
            if isinstance(exc, SemanticError):
                raise
            raise SemanticError("indexing_error") from None

    if snapshot is None:
        delete_count = 0 if collection_missing else len(existing)
        return {
            "chunks": 0,
            "embed": 0,
            "unchanged": 0,
            "delete": delete_count,
            "missing": 1,
        }

    existing_by_id: dict[str, dict[str, Any]] = {}
    for item in existing:
        if not isinstance(item, dict):
            continue
        point_id = item.get("id")
        if point_id is not None:
            existing_by_id[str(point_id)] = item

    if collection_missing:
        embed_count = len(desired_by_id)
        unchanged = 0
        stale_delete = 0
    else:
        embed_count = 0
        for point_id, chunk in desired_by_id.items():
            matched = existing_by_id.get(point_id)
            if matched is None:
                embed_count += 1
                continue
            payload = matched.get("payload")
            payload_dict = payload if isinstance(payload, dict) else {}
            stored_key = payload_dict.get("chunk_key")
            if (
                payload_dict.get("content_hash") != chunk.content_hash
                or (stored_key is not None and stored_key != chunk.key)
            ):
                embed_count += 1
        unchanged = len(desired_by_id) - embed_count
        stale_delete = sum(
            1 for point_id in existing_by_id if point_id not in desired_by_id
        )
    return {
        "chunks": len(desired_by_id),
        "embed": embed_count,
        "unchanged": unchanged,
        "delete": stale_delete,
        "missing": 0,
    }


async def _dry_run(
    sessionmaker: Any,
    ids: list[int],
) -> int:
    indexer = indexer_module.SemanticIndexer(sessionmaker=sessionmaker)
    semantic = await _load_semantic(indexer)
    clients: indexer_module.SemanticClients | None = None
    if semantic.enabled and semantic.qdrant_url:
        try:
            clients = await _resolve_clients(indexer, semantic)
        except Exception:
            print("semantic_client_error", file=sys.stderr)
            return 1
    for doc_id in ids:
        try:
            counts = await _dry_run_document(indexer, doc_id, semantic, clients)
        except Exception as exc:
            code = (
                exc.code if isinstance(exc, SemanticError) else "indexing_error"
            )
            print(f"doc_id={doc_id} error={code}", file=sys.stderr)
            return 1
        print(
            f"doc_id={doc_id} chunks={counts['chunks']} "
            f"embed={counts['embed']} unchanged={counts['unchanged']} "
            f"delete={counts['delete']} missing={counts['missing']}"
        )
    return 0


async def _force_mark_and_claim(
    indexer: indexer_module.SemanticIndexer,
    doc_id: int,
    semantic: SemanticSettings,
) -> tuple[int, str | None, int]:
    lease = indexer.lease_seconds(semantic)
    now = indexer._now()
    async with indexer._sessions()() as session:
        await mark_document_dirty(
            session,
            doc_id,
            create_if_enabled=False,
            force=True,
            now=now,
        )
        state = await session.get(SemanticIndexState, doc_id)
        if state is None:
            await session.rollback()
            return 0, None, 0
        target_seq = int(state.dirty_seq)
        attempts = int(state.attempts)
        token = await claim_document(
            session,
            doc_id,
            target_seq=target_seq,
            mode="full",
            now=now,
            lease_seconds=lease,
        )
        await session.commit()
    return target_seq, token, attempts


async def _claim_current(
    indexer: indexer_module.SemanticIndexer,
    doc_id: int,
    semantic: SemanticSettings,
) -> tuple[int, str | None, int, bool, bool]:
    lease = indexer.lease_seconds(semantic)
    now = indexer._now()
    async with indexer._sessions()() as session:
        state = await session.get(
            SemanticIndexState, doc_id, populate_existing=True
        )
        if state is None:
            await session.rollback()
            return 0, None, 0, False, False
        target_seq = int(state.dirty_seq)
        attempts = int(state.attempts)
        done = (
            int(state.indexed_seq) >= target_seq
            and int(state.cleanup_seq) >= target_seq
        )
        if done:
            await session.rollback()
            return target_seq, None, attempts, True, True
        token = await claim_document(
            session,
            doc_id,
            target_seq=target_seq,
            mode="full",
            now=now,
            lease_seconds=lease,
        )
        await session.commit()
    return target_seq, token, attempts, False, done


async def _apply_document(
    indexer: indexer_module.SemanticIndexer,
    doc_id: int,
    semantic: SemanticSettings,
    clients: indexer_module.SemanticClients,
) -> tuple[str, indexer_module.ReconcileResult | None]:
    target_seq, token, attempts = await _force_mark_and_claim(
        indexer, doc_id, semantic
    )
    deadline = time.monotonic() + max(0.0, REINDEX_CLAIM_WAIT_TIMEOUT_S)
    while token is None:
        if time.monotonic() >= deadline:
            return "deferred", None
        await asyncio.sleep(max(0.001, REINDEX_CLAIM_WAIT_INTERVAL_S))
        target_seq, token, attempts, done, _ = await _claim_current(
            indexer, doc_id, semantic
        )
        if done:
            return "success", indexer_module.ReconcileResult(
                document_id=doc_id, mode="full"
            )
        if token is None and time.monotonic() >= deadline:
            return "deferred", None
    status, result = await indexer._execute_claimed(
        doc_id,
        target_seq,
        token,
        attempts,
        semantic,
        clients,
        "full",
    )
    if status == "stale":
        return "failed", result
    if status == "failed":
        return "failed", result
    return "success", result


async def _apply(
    sessionmaker: Any,
    ids: list[int],
) -> int:
    indexer = indexer_module.SemanticIndexer(sessionmaker=sessionmaker)
    semantic = await _load_semantic(indexer)
    if not (semantic.enabled and semantic.indexing_enabled):
        print("semantic_indexing_disabled", file=sys.stderr)
        return 2
    try:
        clients = await _resolve_clients(indexer, semantic)
    except Exception:
        print("semantic_client_error", file=sys.stderr)
        return 1
    failed = False
    deferred = False
    for doc_id in ids:
        status, result = await _apply_document(
            indexer, doc_id, semantic, clients
        )
        if status == "success":
            if result is None:
                result = indexer_module.ReconcileResult(
                    document_id=doc_id, mode="full"
                )
            print(
                f"doc_id={doc_id} chunks={result.chunks} "
                f"embed={result.embedded} unchanged="
                f"{max(0, result.chunks - result.embedded)} "
                f"delete={result.deleted}"
            )
        elif status == "deferred":
            deferred = True
            print("deferred")
        else:
            failed = True
            print(f"doc_id={doc_id} failed", file=sys.stderr)
    if failed:
        return 1
    if deferred:
        return 3
    return 0


async def _reindex_semantic(
    *,
    doc_id: int | None,
    all_documents: bool,
    apply: bool,
) -> int:
    sessionmaker = db_module.get_sessionmaker()
    ids = await _select_document_ids(
        sessionmaker,
        doc_id=doc_id,
        all_documents=all_documents,
    )
    if apply:
        return await _apply(sessionmaker, ids)
    return await _dry_run(sessionmaker, ids)


async def _semantic_check(query: str | None) -> int:
    if query is not None and len(query) > semantic_check_module.MAX_QUERY_CHARS:
        print(json.dumps({"error_code": "query_too_long"}))
        return 1
    try:
        async with db_module.session_scope() as session:
            result = await semantic_check_module.run_semantic_check(
                session, query=query
            )
    except Exception:
        print(json.dumps({"error_code": "semantic_check_error"}))
        return 1
    finally:
        await db_module.dispose_engine()
    print(json.dumps(result, ensure_ascii=False))
    return 0 if semantic_check_module.semantic_check_ok(result) else 1


USER_PASSWORD_STDIN_MAX_BYTES = 1027


def _configured_admin_username() -> str | None:
    """Tolerant read of SCRIBE_ADMIN_USERNAME (typed settings land in stage 044).

    Absence or an invalid value never blocks user management.
    """
    raw = os.environ.get("SCRIBE_ADMIN_USERNAME")
    if not raw:
        return None
    try:
        return canonicalize_username(raw)
    except AuthValidationError:
        return None


def _warn_configured_admin(username: str) -> None:
    if _configured_admin_username() == username:
        print(
            "warning: configured admin username; settings access follows "
            "SCRIBE_ADMIN_USERNAME or fails closed",
            file=sys.stderr,
        )


def _read_password_stdin() -> str | None:
    """Read at most 1027 raw bytes; None means reject without any write.

    Exactly one trailing line ending is stripped (CRLF first, then a single
    LF or CR); the remainder must decode as UTF-8.
    """
    stream = sys.stdin
    buffer = getattr(stream, "buffer", None)
    raw: bytes
    if buffer is not None:
        raw = buffer.read(USER_PASSWORD_STDIN_MAX_BYTES)
    else:
        raw = stream.read(USER_PASSWORD_STDIN_MAX_BYTES).encode("utf-8")
    if len(raw) >= USER_PASSWORD_STDIN_MAX_BYTES:
        return None
    if raw.endswith(b"\r\n"):
        raw = raw[:-2]
    elif raw.endswith(b"\n") or raw.endswith(b"\r"):
        raw = raw[:-1]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _resolve_password(*, password_stdin: bool) -> tuple[str | None, str | None]:
    """Return (password, error_code); password is None when input failed."""
    if password_stdin:
        password = _read_password_stdin()
        if password is None:
            return None, "invalid_password"
        return password, None
    first = getpass.getpass("Password: ")
    second = getpass.getpass("Repeat password: ")
    if first != second:
        return None, "password_mismatch"
    return first, None


def _hash_or_error(password: str) -> tuple[str | None, str | None]:
    try:
        return hash_password(password), None
    except AuthValidationError:
        return None, "invalid_password"


async def _adopt_unowned_rows(
    session: AsyncSession, user_id: int
) -> tuple[int, int]:
    """Assign all currently NULL-owned documents/folders to user_id.

    Guarded UPDATE ... WHERE owner_id IS NULL semantics: owned rows are never
    reassigned. RETURNING captures exactly the rows affected by each guarded
    statement, and semantic redirtying iterates exactly the returned adopted
    document IDs; no new semantic rows are created.
    """
    doc_result = await session.execute(
        update(Document)
        .where(Document.owner_id.is_(None))
        .values(owner_id=user_id)
        .returning(Document.id)
    )
    doc_ids = [int(row[0]) for row in doc_result.all()]
    folder_result = await session.execute(
        update(Folder)
        .where(Folder.owner_id.is_(None))
        .values(owner_id=user_id)
        .returning(Folder.id)
    )
    folder_count = len(folder_result.all())
    for doc_id in doc_ids:
        await mark_document_dirty(session, doc_id, create_if_enabled=False)
    return len(doc_ids), folder_count


async def _user_add(args: argparse.Namespace) -> int:
    try:
        canonical = canonicalize_username(args.username)
    except AuthValidationError:
        print("invalid_username", file=sys.stderr)
        return 2
    password, error = _resolve_password(password_stdin=args.password_stdin)
    if password is None:
        print(error or "invalid_password", file=sys.stderr)
        return 2
    password_hash, error = _hash_or_error(password)
    if password_hash is None:
        print(error or "invalid_password", file=sys.stderr)
        return 2
    doc_count = 0
    folder_count = 0
    async with db_module.session_scope() as session:
        existing = await session.scalar(
            select(User.id).where(User.username == canonical)
        )
        if existing is not None:
            print("username_taken", file=sys.stderr)
            return 1
        user = User(username=canonical, password_hash=password_hash)
        session.add(user)
        try:
            await session.flush()
        except IntegrityError:
            await session.rollback()
            print("username_taken", file=sys.stderr)
            return 1
        if args.adopt_unowned:
            doc_count, folder_count = await _adopt_unowned_rows(session, user.id)
        await sharing_service.ensure_shared_folder(session, int(user.id), commit=False)
        await session.commit()
    print(
        f"user_created username={canonical} "
        f"documents_adopted={doc_count} folders_adopted={folder_count}"
    )
    return 0


async def _user_list() -> int:
    async with db_module.session_scope() as session:
        users = list(
            (await session.execute(select(User).order_by(User.id.asc())))
            .scalars()
            .all()
        )
        user_ids = [int(user.id) for user in users]
        doc_counts: dict[int, int] = {}
        folder_counts: dict[int, int] = {}
        if user_ids:
            doc_rows = (
                await session.execute(
                    select(Document.owner_id, func.count(Document.id))
                    .where(Document.owner_id.in_(user_ids))
                    .group_by(Document.owner_id)
                )
            ).all()
            doc_counts = {
                int(owner_id): int(count)
                for owner_id, count in doc_rows
                if owner_id is not None
            }
            folder_rows = (
                await session.execute(
                    select(Folder.owner_id, func.count(Folder.id))
                    .where(Folder.owner_id.in_(user_ids))
                    .group_by(Folder.owner_id)
                )
            ).all()
            folder_counts = {
                int(owner_id): int(count)
                for owner_id, count in folder_rows
                if owner_id is not None
            }
    for user in users:
        print(
            f"id={user.id} username={user.username} "
            f"created_at={user.created_at.isoformat()} "
            f"documents={doc_counts.get(int(user.id), 0)} "
            f"folders={folder_counts.get(int(user.id), 0)}"
        )
    return 0


async def _user_edit(args: argparse.Namespace) -> int:
    if args.new_name is None and not args.reset_password:
        print("no_changes_requested", file=sys.stderr)
        return 2
    try:
        canonical = canonicalize_username(args.username)
    except AuthValidationError:
        print("invalid_username", file=sys.stderr)
        return 2
    new_canonical: str | None = None
    if args.new_name is not None:
        try:
            new_canonical = canonicalize_username(args.new_name)
        except AuthValidationError:
            print("invalid_username", file=sys.stderr)
            return 2
    renaming = new_canonical is not None and new_canonical != canonical
    if not renaming and not args.reset_password:
        print("no_changes_requested", file=sys.stderr)
        return 2
    password_hash: str | None = None
    if args.reset_password:
        password, error = _resolve_password(password_stdin=args.password_stdin)
        if password is None:
            print(error or "invalid_password", file=sys.stderr)
            return 2
        password_hash, error = _hash_or_error(password)
        if password_hash is None:
            print(error or "invalid_password", file=sys.stderr)
            return 2
    revoked = 0
    async with db_module.session_scope() as session:
        user = (
            await session.execute(select(User).where(User.username == canonical))
        ).scalar_one_or_none()
        if user is None:
            print("user_not_found", file=sys.stderr)
            return 1
        if renaming and new_canonical is not None:
            duplicate = await session.scalar(
                select(User.id).where(User.username == new_canonical)
            )
            if duplicate is not None:
                print("username_taken", file=sys.stderr)
                return 1
            user.username = new_canonical
        if password_hash is not None:
            user.password_hash = password_hash
            result = await session.execute(
                delete(AuthSession).where(AuthSession.user_id == user.id)
            )
            revoked = int(cast("CursorResult[Any]", result).rowcount)
        await session.commit()
    if renaming:
        _warn_configured_admin(canonical)
    print(
        f"user_updated username={new_canonical or canonical} "
        f"sessions_revoked={revoked}"
    )
    return 0


async def _shared_root_has_content(session: AsyncSession, folder_id: int) -> bool:
    """True when a shared root holds inner folders, documents, or placements."""
    child_folder_id = await session.scalar(
        select(Folder.id).where(Folder.parent_id == folder_id).limit(1)
    )
    if child_folder_id is not None:
        return True
    child_document_id = await session.scalar(
        select(Document.id).where(Document.folder_id == folder_id).limit(1)
    )
    if child_document_id is not None:
        return True
    share_id = await session.scalar(
        select(DocumentShare.id)
        .where(DocumentShare.folder_id == folder_id)
        .limit(1)
    )
    return share_id is not None


async def _user_delete(args: argparse.Namespace) -> int:
    try:
        canonical = canonicalize_username(args.username)
    except AuthValidationError:
        print("invalid_username", file=sys.stderr)
        return 2
    _warn_configured_admin(canonical)
    async with db_module.session_scope() as session:
        user = (
            await session.execute(select(User).where(User.username == canonical))
        ).scalar_one_or_none()
        if user is None:
            print("user_not_found", file=sys.stderr)
            return 1
        owned_doc_ids = [
            int(item)
            for item in (
                await session.execute(
                    select(Document.id)
                    .where(Document.owner_id == user.id)
                    .order_by(Document.id.asc())
                )
            )
            .scalars()
            .all()
        ]
        owned_folder_rows = [
            (int(folder_id), kind)
            for folder_id, kind in (
                await session.execute(
                    select(Folder.id, Folder.kind)
                    .where(Folder.owner_id == user.id)
                    .order_by(Folder.id.asc())
                )
            ).all()
        ]
        owned_folder_ids = [folder_id for folder_id, _kind in owned_folder_rows]
        shared_root_ids = {
            folder_id
            for folder_id, kind in owned_folder_rows
            if kind == sharing_service.SHARED_FOLDER_KIND
        }
        # A bare automatically created empty shared root is not user data;
        # real inner organization still counts.
        data_folder_ids = [
            folder_id
            for folder_id in owned_folder_ids
            if folder_id not in shared_root_ids
        ]
        for root_id in sorted(shared_root_ids):
            if await _shared_root_has_content(session, root_id):
                data_folder_ids.append(root_id)
        if (owned_doc_ids or data_folder_ids) and not args.purge:
            print("user_owns_data", file=sys.stderr)
            return 1
        if args.purge and not args.yes:
            try:
                answer = input(f"Type '{canonical}' to confirm deletion: ")
            except EOFError:
                answer = ""
            if answer.strip() != canonical:
                print("confirmation_mismatch", file=sys.stderr)
                return 1
        if args.purge:
            for doc_id in owned_doc_ids:
                await delete_document(session, doc_id)
            parent_map = {
                int(folder_id): parent_id
                for folder_id, parent_id in (
                    await session.execute(select(Folder.id, Folder.parent_id))
                ).all()
            }

            def _depth(folder_id: int) -> int:
                depth = 0
                seen: set[int] = set()
                current: int | None = folder_id
                while current is not None and current not in seen:
                    parent = parent_map.get(current)
                    if parent is None:
                        break
                    seen.add(current)
                    current = parent
                    depth += 1
                return depth

            if owned_folder_ids:
                # Purge is destructive: drop share placements pointing into the
                # owned subtree so inner folders do not block deletion.
                await session.execute(
                    delete(DocumentShare).where(
                        DocumentShare.folder_id.in_(owned_folder_ids)
                    )
                )
            for folder_id in sorted(
                owned_folder_ids, key=lambda fid: (-_depth(fid), fid)
            ):
                try:
                    await delete_folder(
                        session, folder_id, force=folder_id in shared_root_ids
                    )
                except FolderNotEmptyError:
                    print("folder_not_empty", file=sys.stderr)
                    return 1
        else:
            for root_id in sorted(shared_root_ids):
                if root_id not in data_folder_ids:
                    root = await session.get(Folder, root_id)
                    if root is not None:
                        await session.delete(root)
        await session.delete(user)
        await session.commit()
    print(
        f"user_deleted username={canonical} "
        f"documents_deleted={len(owned_doc_ids)} "
        f"folders_deleted={len(owned_folder_ids)}"
    )
    return 0


async def _user_adopt_unowned(args: argparse.Namespace) -> int:
    try:
        canonical = canonicalize_username(args.username)
    except AuthValidationError:
        print("invalid_username", file=sys.stderr)
        return 2
    async with db_module.session_scope() as session:
        user_id = await session.scalar(
            select(User.id).where(User.username == canonical)
        )
        if user_id is None:
            print("user_not_found", file=sys.stderr)
            return 1
        doc_count, folder_count = await _adopt_unowned_rows(session, int(user_id))
        await session.commit()
    print(
        f"adoption_complete documents_adopted={doc_count} "
        f"folders_adopted={folder_count}"
    )
    return 0


async def _user_command(args: argparse.Namespace) -> int:
    if args.user_command == "add":
        return await _user_add(args)
    if args.user_command == "list":
        return await _user_list()
    if args.user_command == "edit":
        return await _user_edit(args)
    if args.user_command == "delete":
        return await _user_delete(args)
    return await _user_adopt_unowned(args)


async def _user_command_and_dispose(args: argparse.Namespace) -> int:
    try:
        return await _user_command(args)
    finally:
        await db_module.dispose_engine()


def main(argv: list[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    for token in argv:
        if token.startswith("--password") and token != "--password-stdin":
            print("password_must_not_be_an_argument", file=sys.stderr)
            raise SystemExit(2)
    parser = argparse.ArgumentParser(prog="scribe")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser(
        "set-llm-key",
        help="Read the LLM API key from stdin and store it encrypted for the current base URL",
    )
    reindex_parser = subparsers.add_parser(
        "reindex-semantic",
        help="Inspect or explicitly reindex semantic document chunks",
    )
    selection = reindex_parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--doc-id", dest="doc_id", type=int)
    selection.add_argument("--all", dest="all_documents", action="store_true")
    reindex_parser.add_argument("--apply", dest="apply", action="store_true")
    check_parser = subparsers.add_parser(
        "semantic-check",
        help="Check semantic embedding and Qdrant connectivity",
    )
    check_parser.add_argument("--query", dest="query", default=None)
    user_parser = subparsers.add_parser(
        "user",
        help="Manage operator users; passwords are never command arguments",
    )
    user_sub = user_parser.add_subparsers(dest="user_command", required=True)
    add_parser = user_sub.add_parser(
        "add",
        help=(
            "Create a user; the password is typed interactively or read from "
            "stdin with --password-stdin, never as an argument"
        ),
        allow_abbrev=False,
    )
    add_parser.add_argument("username")
    add_parser.add_argument(
        "--password-stdin", dest="password_stdin", action="store_true"
    )
    add_parser.add_argument(
        "--adopt-unowned", dest="adopt_unowned", action="store_true"
    )
    user_sub.add_parser("list", help="List users", allow_abbrev=False)
    edit_parser = user_sub.add_parser(
        "edit",
        help=(
            "Rename a user or reset its password; the new password is typed "
            "interactively or read from stdin with --password-stdin"
        ),
        allow_abbrev=False,
    )
    edit_parser.add_argument("username")
    edit_parser.add_argument("--new-name", dest="new_name", default=None)
    edit_parser.add_argument(
        "--reset-password", dest="reset_password", action="store_true"
    )
    edit_parser.add_argument(
        "--password-stdin", dest="password_stdin", action="store_true"
    )
    delete_parser = user_sub.add_parser(
        "delete",
        help=(
            "Delete a user; --purge also deletes owned data and requires "
            "--yes or a typed username confirmation"
        ),
        allow_abbrev=False,
    )
    delete_parser.add_argument("username")
    delete_parser.add_argument("--purge", action="store_true")
    delete_parser.add_argument("--yes", action="store_true")
    adopt_parser = user_sub.add_parser(
        "adopt-unowned",
        help="Assign all unowned documents and folders to an existing user",
        allow_abbrev=False,
    )
    adopt_parser.add_argument("username")
    args = parser.parse_args(argv)

    if args.command == "set-llm-key":
        try:
            status = _run_coroutine(_set_llm_key_from_stdin())
        except InvalidLlmKeyError as exc:
            print("invalid_api_key", file=sys.stderr)
            raise SystemExit(2) from exc
        except SecretKeyNotConfiguredError as exc:
            print("secret_key_not_configured", file=sys.stderr)
            raise SystemExit(2) from exc
        print(f"llm_key stored: source={status.source}")
        return

    if args.command == "reindex-semantic":
        code = _run_coroutine(
            _reindex_semantic(
                doc_id=args.doc_id,
                all_documents=bool(args.all_documents),
                apply=bool(args.apply),
            )
        )
        if code != 0:
            raise SystemExit(code)
        return

    if args.command == "semantic-check":
        code = _run_coroutine(_semantic_check(args.query))
        if code != 0:
            raise SystemExit(code)
        return

    if args.command == "user":
        code = _run_coroutine(_user_command_and_dispose(args))
        if code != 0:
            raise SystemExit(code)
        return

    run_server()


if __name__ == "__main__":
    main()
