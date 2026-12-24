import argparse
import asyncio
import concurrent.futures
import json
import sys
import time
from collections.abc import Coroutine
from typing import Any

import uvicorn
from sqlalchemy import select

from scribe import db as db_module
from scribe.app import create_app
from scribe.config import get_settings
from scribe.crypto import SecretKeyNotConfiguredError
from scribe.models import Document, SemanticIndexState
from scribe.semantic import check as semantic_check_module
from scribe.semantic import indexer as indexer_module
from scribe.semantic.chunking import chunk_blocks, chunk_point_id
from scribe.semantic.errors import SemanticError
from scribe.semantic.outbox import claim_document, mark_document_dirty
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


def main(argv: list[str] | None = None) -> None:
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

    run_server()


if __name__ == "__main__":
    main()
