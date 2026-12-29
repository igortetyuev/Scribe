import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from scribe.api.auth import (
    require_admin,
    require_auth,
)
from scribe.api.auth import router as auth_router
from scribe.api.documents import router as documents_router
from scribe.api.folders import router as folders_router
from scribe.api.scribe_ws import router as scribe_ws_router
from scribe.api.semantic import router as semantic_router
from scribe.api.settings import router as settings_router
from scribe.api.sharing import owner_shares_router, sharing_router
from scribe.config import get_settings
from scribe.db import (
    acquire_advisory_lock,
    get_engine,
    get_sessionmaker,
    release_advisory_lock,
)
from scribe.security import (
    BodySizeLimitMiddleware,
    CsrfMiddleware,
    TrustedHostMiddleware,
)
from scribe.semantic.indexer import semantic_indexer
from scribe.services import scribing as scribing_service
from scribe.services import worker as worker_service
from scribe.services.auth import (
    AuthValidationError,
    LoginThrottle,
    canonicalize_username,
    cleanup_expired_login_failures,
    cleanup_expired_sessions,
)

logger = logging.getLogger(__name__)

# Keep third-party clients from logging headers, parameters, or bodies.
for _noisy_logger in ("httpx", "httpcore", "aiosqlite", "sqlalchemy.engine"):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)


async def _validation_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    errors = exc.errors() if isinstance(exc, RequestValidationError) else []
    sanitized = [
        {
            "loc": list(error.get("loc", ())),
            "msg": str(error.get("msg", "")),
            "type": str(error.get("type", "")),
        }
        for error in errors
    ]
    return JSONResponse(status_code=422, content={"detail": sanitized})


async def _session_cleanup_loop() -> None:
    """Periodically delete expired/idle-expired auth sessions and old throttle rows."""
    while True:
        await asyncio.sleep(3600)  # Run every hour.
        try:
            async with get_sessionmaker()() as session:
                deleted = await cleanup_expired_sessions(session)
                if deleted > 0:
                    logger.info("session_cleanup deleted=%s", deleted)
                failures_deleted = await cleanup_expired_login_failures(session)
                if failures_deleted > 0:
                    logger.info("login_failure_cleanup deleted=%s", failures_deleted)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("session_cleanup_error")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    lock_connection = await acquire_advisory_lock(get_engine())
    cleanup_task: asyncio.Task[None] | None = None
    try:
        await worker_service.worker_manager.startup()
        semantic_indexer.start()
        cleanup_task = asyncio.create_task(
            _session_cleanup_loop(), name="session-cleanup"
        )
        yield
    finally:
        if cleanup_task is not None:
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task
        try:
            await scribing_service.shutdown()
        finally:
            try:
                await semantic_indexer.shutdown()
            finally:
                try:
                    await worker_service.worker_manager.shutdown()
                finally:
                    await release_advisory_lock(lock_connection)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="scribe", lifespan=lifespan)
    app.add_exception_handler(RequestValidationError, _validation_exception_handler)
    app.add_middleware(BodySizeLimitMiddleware)
    app.add_middleware(CsrfMiddleware)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=settings.allowed_host_list,
    )
    app.state.login_throttle = LoginThrottle()

    raw_admin = settings.admin_username.strip()
    if raw_admin:
        try:
            canonicalize_username(raw_admin)
        except AuthValidationError:
            # Never log the invalid value itself.
            logger.warning("invalid_admin_username")

    app.include_router(auth_router)
    app.include_router(settings_router, dependencies=[Depends(require_admin)])
    app.include_router(semantic_router, dependencies=[Depends(require_admin)])
    app.include_router(documents_router, dependencies=[Depends(require_auth)])
    app.include_router(folders_router, dependencies=[Depends(require_auth)])
    app.include_router(
        owner_shares_router, dependencies=[Depends(require_auth)]
    )
    app.include_router(sharing_router, dependencies=[Depends(require_auth)])
    app.include_router(scribe_ws_router)

    @app.get("/api/healthz")
    async def healthz() -> JSONResponse:
        # Static public liveness oracle only: no database query, so the
        # endpoint never exposes DB status/topology, even when the DB is down.
        return JSONResponse(content={"status": "ok"})

    web_dist = settings.web_dist
    if web_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(web_dist), html=True), name="web")

    return app


app = create_app()
