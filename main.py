"""Application entry: FastAPI app assembly and lifespan."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import redis.asyncio as redis
from fastapi import FastAPI

from api.routes import health
from api.chat import router as chat_router
from api.knowledge import router as knowledge_router
from api.webhook import router as webhook_router
from core.config import DOTENV_PATH, get_settings
from core.exceptions import register_exception_handlers

_log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Wire async Redis for services (e.g. MemoryService)."""
    settings = get_settings()
    _log.info(
        "nexus_startup dotenv=%s exists=%s feishu_encrypt=%s feishu_app=%s http_listen_port=%s",
        DOTENV_PATH,
        DOTENV_PATH.is_file(),
        bool(settings.feishu_encrypt_key and settings.feishu_encrypt_key.get_secret_value().strip()),
        bool((settings.feishu_app_id or "").strip()),
        settings.http_listen_port,
    )
    import services.knowledge_service as _knowledge_service_mod

    _log.info(
        "knowledge_service loaded from %s (if ingest errors mismatch disk, restart uvicorn)",
        _knowledge_service_mod.__file__,
    )
    if settings.rag_enabled and (settings.rag_chroma_persist_dir or "").strip():
        _rp = Path(settings.rag_chroma_persist_dir)
        _log.info(
            "rag_chroma_persist_dir=%s exists=%s",
            settings.rag_chroma_persist_dir,
            _rp.is_dir(),
        )
    redis_client = redis.from_url(
        str(settings.redis_url),
        encoding="utf-8",
        decode_responses=True,
    )
    app.state.redis = redis_client
    try:
        yield
    finally:
        await redis_client.aclose()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )
    register_exception_handlers(app)
    app.include_router(health.router, tags=["health"])
    app.include_router(chat_router)
    app.include_router(knowledge_router)
    app.include_router(webhook_router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    _settings = get_settings()
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=_settings.http_listen_port,
        reload=_settings.debug,
    )
